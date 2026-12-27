//! What the system loader needs from a lane, read from the binaries the
//! lane ships: the load commands of a Mach-O image on macOS and the import
//! tables of a PE image on Windows. Linux asks `ldd` instead
//! ([`missing_shared_libs_in`]).
//!
//! A file the readers cannot make sense of is an unknown, never a missing
//! library: a lane is recorded broken only on a name its format states.
//! Constants and layouts follow LLVM's `llvm/BinaryFormat/MachO.def` and
//! MinGW-w64's `winnt.h`.

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use super::health::{is_elf, missing_shared_libs_in};

/// Bytes one read may return; headers and their tables stay far below it.
const READ_CAP: usize = 1 << 20;
/// Slices a universal binary may list; the toolchains emit a handful.
const MAX_FAT_SLICES: usize = 64;

const MACHO_MAGIC_64: u32 = 0xfeed_facf;
const FAT_MAGIC: u32 = 0xcafe_babe;
const MACHO_HEADER: usize = 32;
const FAT_HEADER: usize = 8;
const FAT_ENTRY: usize = 20;
const LC_LOAD_DYLIB: u32 = 0x0c;
const LC_RPATH: u32 = 0x8000_001c;
const LC_LAZY_LOAD_DYLIB: u32 = 0x20;
const LC_REEXPORT_DYLIB: u32 = 0x8000_001f;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x8000_0023;
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;

const PE_SIGNATURE: u32 = 0x0000_4550;
const DOS_HEADER: usize = 0x40;
/// The `PE\0\0` signature and the COFF header that follows it.
const COFF_HEADER: usize = 24;
const SECTION_ENTRY: usize = 40;
const IMPORT_DESCRIPTOR: usize = 20;
const DELAY_DESCRIPTOR: usize = 32;
const DATA_DIRECTORIES: usize = 16;
const DIRECTORY_IMPORT: usize = 1;
const DIRECTORY_DELAY_IMPORT: usize = 13;
/// The longest library name read; a real one is a few dozen bytes.
const NAME_CAP: usize = 256;

/// Reads a slice of an image starting at a file offset; fewer bytes than
/// asked for means the image ends there.
type ReadImage<'a> = dyn FnMut(u64, usize) -> Result<Vec<u8>> + 'a;

/// Libraries the system loader cannot resolve for a lane on this host.
/// Empty = everything resolves, or the host cannot say (the server is not
/// a native image, a table does not parse, Windows names no system
/// directory): unknown never counts as broken.
///
/// Linux asks `ldd` for the server and every shared object beside it;
/// macOS reads the load commands of the server and every `.dylib` beside
/// it; Windows reads the import tables of the server and every `.dll`
/// beside it.
#[must_use]
pub fn missing_shared_libs(server: &Path) -> Vec<String> {
    if cfg!(target_os = "macos") {
        return missing_dylibs(server);
    }
    if cfg!(windows) {
        return missing_dlls(server);
    }
    if !is_elf(server) {
        return Vec::new();
    }
    missing_shared_libs_in(server, None).unwrap_or_default()
}

/// The Mach-O libraries the server and the `.dylib` files beside it load
/// and no run path reaches.
#[must_use]
pub(crate) fn missing_dylibs(server: &Path) -> Vec<String> {
    let Some(dir) = server.parent() else {
        return Vec::new();
    };
    let mut missing = MissingLibraries::default();
    missing.add(missing_dylib_imports(server, dir).into_iter().flatten());
    for file in lane_binaries(dir, "dylib") {
        missing.add(missing_dylib_imports(&file, dir).into_iter().flatten());
    }
    missing.names
}

/// [`missing_dylibs`] for one file; `None` when the file is no Mach-O
/// image or does not parse, so nothing can be said about it.
#[must_use]
pub(crate) fn missing_dylib_imports(file: &Path, server_dir: &Path) -> Option<Vec<String>> {
    let mut read = file_reader(file).ok()?;
    let libraries = macho_libraries(&mut read).ok()?;
    let loader_dir = file.parent()?;
    let missing = libraries
        .required
        .into_iter()
        .filter(|install| !dylib_exists(install, &libraries.rpaths, loader_dir, server_dir))
        .collect();
    Some(missing)
}

/// Whether a Mach-O image finds a library it loads: the run paths are the
/// image's own, `@loader_path` is the image's directory and
/// `@executable_path` the server's. The system's libraries live in the
/// shared cache, so their files need not exist.
#[must_use]
fn dylib_exists(install: &str, rpaths: &[String], loader_dir: &Path, server_dir: &Path) -> bool {
    if install.starts_with("/usr/lib/") || install.starts_with("/System/") {
        return true;
    }
    match (
        expand_special(install, loader_dir, server_dir),
        install.strip_prefix("@rpath/"),
    ) {
        (Some(path), _) => path.exists(),
        (None, Some(leaf)) => rpaths
            .iter()
            .map(|rpath| rpath_base(rpath, loader_dir, server_dir))
            .any(|base| base.join(leaf).exists()),
        (None, None) => Path::new(install).exists(),
    }
}

/// A run path as a directory: `@loader_path` and `@executable_path` lead
/// where they do for an install name, anything else is taken as a path.
#[must_use]
fn rpath_base(rpath: &str, loader_dir: &Path, server_dir: &Path) -> PathBuf {
    expand_special(rpath, loader_dir, server_dir).unwrap_or_else(|| PathBuf::from(rpath))
}

/// A path starting with `@loader_path` or `@executable_path`, joined to
/// the directory that token names; `..` stays for the file system to
/// resolve, as it does for the loader.
#[must_use]
fn expand_special(path: &str, loader_dir: &Path, server_dir: &Path) -> Option<PathBuf> {
    let (dir, rest) = match path.strip_prefix("@loader_path") {
        Some(rest) => (loader_dir, rest),
        None => (server_dir, path.strip_prefix("@executable_path")?),
    };
    Some(dir.join(rest.trim_start_matches('/')))
}

/// The PE libraries the server and the `.dll` files beside it import and
/// no directory of the search order holds.
#[must_use]
pub(crate) fn missing_dlls_in(
    server: &Path,
    system_dirs: &[PathBuf],
    path_dirs: &[PathBuf],
) -> Vec<String> {
    let Some(dir) = server.parent() else {
        return Vec::new();
    };
    let mut missing = MissingLibraries::default();
    missing.add(
        missing_dll_imports(server, dir, system_dirs, path_dirs)
            .into_iter()
            .flatten(),
    );
    for file in lane_binaries(dir, "dll") {
        missing.add(
            missing_dll_imports(&file, dir, system_dirs, path_dirs)
                .into_iter()
                .flatten(),
        );
    }
    missing.names
}

/// The Windows directories a DLL is looked for in after the server's own:
/// the system directory and its root from `SystemRoot`, then each `PATH`
/// entry. `None` when the host names no `SystemRoot`: nothing can be said.
#[must_use]
pub(crate) fn host_dll_search_dirs() -> Option<(Vec<PathBuf>, Vec<PathBuf>)> {
    let root = PathBuf::from(std::env::var_os("SystemRoot")?);
    let path = std::env::var_os("PATH")
        .map(|value| std::env::split_paths(&value).collect())
        .unwrap_or_default();
    Some((vec![root.join("System32"), root], path))
}

/// [`missing_dlls_in`] with the host's own system directory and `PATH`.
#[must_use]
pub(crate) fn missing_dlls(server: &Path) -> Vec<String> {
    let Some((system_dirs, path_dirs)) = host_dll_search_dirs() else {
        return Vec::new();
    };
    missing_dlls_in(server, &system_dirs, &path_dirs)
}

/// [`missing_dlls_in`] for one file; `None` when the file is no PE image
/// or does not parse, so nothing can be said about it.
#[must_use]
pub(crate) fn missing_dll_imports(
    file: &Path,
    server_dir: &Path,
    system_dirs: &[PathBuf],
    path_dirs: &[PathBuf],
) -> Option<Vec<String>> {
    let mut read = file_reader(file).ok()?;
    let libraries = pe_libraries(&mut read).ok()?;
    Some(
        libraries
            .into_iter()
            .filter(|library| !dll_exists(library, server_dir, system_dirs, path_dirs))
            .collect(),
    )
}

/// Whether the Windows loader finds a DLL it imports: the server's
/// directory, the system directories, then `PATH`. An API set is the
/// system's own mapping, whatever file backs it.
#[must_use]
fn dll_exists(
    library: &str,
    server_dir: &Path,
    system_dirs: &[PathBuf],
    path_dirs: &[PathBuf],
) -> bool {
    let lower = library.to_ascii_lowercase();
    if lower.starts_with("api-ms-win-") || lower.starts_with("ext-ms-") {
        return true;
    }
    std::iter::once(server_dir)
        .chain(system_dirs.iter().map(PathBuf::as_path))
        .chain(path_dirs.iter().map(PathBuf::as_path))
        .any(|dir| dir.join(library).exists())
}

/// The files beside the server carrying a file type, sorted by name so
/// the answer of a lane reads the same on every boot.
#[must_use]
fn lane_binaries(dir: &Path, extension: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == extension))
        .collect();
    files.sort();
    files
}

/// Opens a file for the readers: a bounded read at an offset, at most
/// [`READ_CAP`] bytes at a time, so a huge library costs a few small reads.
fn file_reader(file: &Path) -> Result<impl FnMut(u64, usize) -> Result<Vec<u8>>> {
    let mut handle =
        std::fs::File::open(file).with_context(|| format!("open {}", file.display()))?;
    let path = file.display().to_string();
    Ok(move |at: u64, len: usize| {
        let wanted = u64::try_from(len.min(READ_CAP)).context("the read length does not fit")?;
        let mut bytes = Vec::new();
        handle
            .seek(SeekFrom::Start(at))
            .and_then(|_| handle.by_ref().take(wanted).read_to_end(&mut bytes))
            .with_context(|| format!("read {wanted} bytes of {path}"))?;
        Ok(bytes)
    })
}

/// Missing library names in the order the lane states them, each once.
#[derive(Default)]
struct MissingLibraries {
    names: Vec<String>,
    seen: BTreeSet<String>,
}

impl MissingLibraries {
    fn add(&mut self, libraries: impl IntoIterator<Item = String>) {
        for library in libraries {
            if self.seen.insert(library.clone()) {
                self.names.push(library);
            }
        }
    }
}

/// What one Mach-O image states about the libraries it loads.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct MachOLibraries {
    /// Install names the image cannot start without.
    pub(crate) required: Vec<String>,
    /// Run paths the image declares, applied to `@rpath` names.
    pub(crate) rpaths: Vec<String>,
}

/// The libraries a Mach-O image must load, with its run paths.
pub(crate) fn macho_libraries(read: &mut ReadImage<'_>) -> Result<MachOLibraries> {
    let (at, header) = macho_header(read)?;
    let count = usize::try_from(u32::from_le_bytes(bytes_at(&header, 16)?))
        .context("the load command count does not fit")?;
    let size = usize::try_from(u32::from_le_bytes(bytes_at(&header, 20)?))
        .context("the load command table does not fit")?;
    let commands = read_at(read, at + MACHO_HEADER, size)?;
    if count == 0 || commands.len() != size {
        bail!("the load commands are absent or leave the image");
    }
    let mut libraries = MachOLibraries {
        required: Vec::new(),
        rpaths: Vec::new(),
    };
    let mut at = 0;
    for _ in 0..count {
        let command = u32::from_le_bytes(bytes_at(&commands, at)?);
        let size = usize::try_from(u32::from_le_bytes(bytes_at(&commands, at + 4)?))
            .context("a load command does not fit")?;
        if size < 8 || !size.is_multiple_of(8) || size > commands.len() - at {
            bail!("a load command leaves its table");
        }
        let body = &commands[at..at + size];
        match command {
            LC_LOAD_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB | LC_LOAD_UPWARD_DYLIB => {
                libraries.required.push(load_command_string(body, 24)?);
            }
            LC_RPATH => {
                libraries.rpaths.push(load_command_string(body, 12)?);
            }
            // A weak import may be absent, the install name is the image's
            // own, and every other command names no library.
            _ => {}
        }
        at += size;
    }
    if at != commands.len() {
        bail!("the load commands do not fill their table");
    }
    Ok(libraries)
}

/// The string a `dylib` or `rpath` load command carries: its offset
/// stands right after the command's type and size and counts from the
/// command's start; `header` is the command's own size before the string.
fn load_command_string(command: &[u8], header: usize) -> Result<String> {
    let at = usize::try_from(u32::from_le_bytes(bytes_at(command, 8)?))
        .context("the string offset does not fit")?;
    if at < header || at >= command.len() {
        bail!("the string leaves its load command");
    }
    c_string(&command[at..])
}

/// The file offset of the image's header and the header itself: a thin
/// image starts at the file's start, a universal one at the slice this
/// host's CPU runs.
fn macho_header(read: &mut ReadImage<'_>) -> Result<(usize, Vec<u8>)> {
    let header = read_at(read, 0, MACHO_HEADER)?;
    if header.len() != MACHO_HEADER {
        bail!("the file is shorter than a Mach-O header");
    }
    let (thin, universal) = (
        u32::from_le_bytes(bytes_at(&header, 0)?),
        u32::from_be_bytes(bytes_at(&header, 0)?),
    );
    if thin == MACHO_MAGIC_64 {
        return Ok((0, header));
    }
    if universal == FAT_MAGIC {
        return fat_header(read, &header);
    }
    bail!("not a 64-bit Mach-O image")
}

fn fat_header(read: &mut ReadImage<'_>, fat: &[u8]) -> Result<(usize, Vec<u8>)> {
    let slices = usize::try_from(u32::from_be_bytes(bytes_at(fat, 4)?))
        .context("the slice count does not fit")?;
    if slices == 0 || slices > MAX_FAT_SLICES {
        bail!("the universal header states no usable slice count");
    }
    let table = read_at(read, FAT_HEADER, FAT_ENTRY * slices)?;
    if table.len() != FAT_ENTRY * slices {
        bail!("the slice table leaves the file");
    }
    let host = host_cpu_type();
    let types = table
        .as_chunks::<FAT_ENTRY>()
        .0
        .iter()
        .map(|entry| Ok(u32::from_be_bytes(bytes_at(entry, 0)?)))
        .collect::<Result<Vec<_>>>()?;
    let index = types
        .iter()
        .copied()
        .position(|kind| Some(kind) == host)
        .unwrap_or(0);
    let at = usize::try_from(u32::from_be_bytes(bytes_at(&table, FAT_ENTRY * index + 8)?))
        .context("the slice offset does not fit")?;
    let size = usize::try_from(u32::from_be_bytes(bytes_at(
        &table,
        FAT_ENTRY * index + 12,
    )?))
    .context("the slice size does not fit")?;
    let header = read_at(read, at, MACHO_HEADER)?;
    if size < MACHO_HEADER
        || header.len() != MACHO_HEADER
        || u32::from_le_bytes(bytes_at(&header, 0)?) != MACHO_MAGIC_64
    {
        bail!("the slice is not a 64-bit Mach-O image");
    }
    Ok((at, header))
}

/// The CPU type of the slice a universal binary runs on this host;
/// `None` where this is neither an Intel nor an Apple-silicon Mac.
#[must_use]
fn host_cpu_type() -> Option<u32> {
    match std::env::consts::ARCH {
        "x86_64" => Some(CPU_TYPE_X86_64),
        "aarch64" => Some(CPU_TYPE_ARM64),
        _ => None,
    }
}

/// The libraries a PE image imports, the regular ones then the
/// delay-loaded ones.
pub(crate) fn pe_libraries(read: &mut ReadImage<'_>) -> Result<Vec<String>> {
    let headers = PeHeaders::read(read)?;
    let mut libraries = Vec::new();
    if let Some((rva, size)) = headers.directory(DIRECTORY_IMPORT) {
        for descriptor in headers
            .bytes(read, rva, size)?
            .as_chunks::<IMPORT_DESCRIPTOR>()
            .0
        {
            if descriptor.iter().all(|&byte| byte == 0) {
                break;
            }
            let name_at = u32::from_le_bytes(bytes_at(descriptor, 12)?);
            if name_at == 0 {
                bail!("an import descriptor names no library");
            }
            libraries.push(headers.library(read, name_at)?);
        }
    }
    if let Some((rva, size)) = headers.directory(DIRECTORY_DELAY_IMPORT) {
        for descriptor in headers
            .bytes(read, rva, size)?
            .as_chunks::<DELAY_DESCRIPTOR>()
            .0
        {
            if descriptor.iter().all(|&byte| byte == 0) {
                break;
            }
            let attributes = u32::from_le_bytes(bytes_at(descriptor, 0)?);
            let stated = u32::from_le_bytes(bytes_at(descriptor, 4)?);
            // A descriptor written before linking carries addresses; the
            // linked image carries offsets.
            let name_at = if attributes & 1 == 0 {
                headers.offset_of_address(stated)?
            } else {
                stated
            };
            libraries.push(headers.library(read, name_at)?);
        }
    }
    Ok(libraries)
}

/// A PE image's headers: what maps an image address to the file.
struct PeHeaders {
    sections: Vec<PeSection>,
    /// The bytes before the first section, where an address is a file offset.
    headers_size: u32,
    directories: Vec<(u32, u32)>,
    image_base: u64,
}

#[derive(Debug)]
struct PeSection {
    address: u32,
    raw_size: u32,
    raw_at: u32,
}

impl PeHeaders {
    fn read(read: &mut ReadImage<'_>) -> Result<Self> {
        let dos = read_at(read, 0, DOS_HEADER)?;
        if dos.len() != DOS_HEADER || u16::from_le_bytes(bytes_at(&dos, 0)?) != 0x5a4d {
            bail!("not a PE image: no DOS header");
        }
        let at = usize::try_from(u32::from_le_bytes(bytes_at(&dos, 0x3c)?))
            .context("the PE header offset does not fit")?;
        let coff = read_at(read, at, COFF_HEADER)?;
        if coff.len() != COFF_HEADER || u32::from_le_bytes(bytes_at(&coff, 0)?) != PE_SIGNATURE {
            bail!("not a PE image: no PE signature");
        }
        let section_count = usize::from(u16::from_le_bytes(bytes_at(&coff, 6)?));
        let optional_size = usize::from(u16::from_le_bytes(bytes_at(&coff, 20)?));
        let optional = read_at(read, at + COFF_HEADER, optional_size)?;
        if optional.len() != optional_size {
            bail!("the optional header leaves the image");
        }
        let (image_base, directories_at) = match u16::from_le_bytes(bytes_at(&optional, 0)?) {
            0x20b => (u64::from_le_bytes(bytes_at(&optional, 24)?), 112),
            0x10b => (u64::from(u32::from_le_bytes(bytes_at(&optional, 28)?)), 96),
            _ => bail!("the optional header is neither PE32 nor PE32+"),
        };
        let count = usize::try_from(u32::from_le_bytes(bytes_at(&optional, directories_at - 4)?))
            .context("the data directory count does not fit")?;
        let mut directories = Vec::new();
        for index in 0..count.min(DATA_DIRECTORIES) {
            let at = directories_at + 8 * index;
            directories.push((
                u32::from_le_bytes(bytes_at(&optional, at)?),
                u32::from_le_bytes(bytes_at(&optional, at + 4)?),
            ));
        }
        let table = read_at(
            read,
            at + COFF_HEADER + optional_size,
            SECTION_ENTRY * section_count,
        )?;
        if table.len() != SECTION_ENTRY * section_count {
            bail!("the section table leaves the image");
        }
        let sections = table
            .as_chunks::<SECTION_ENTRY>()
            .0
            .iter()
            .map(|entry| {
                Ok(PeSection {
                    address: u32::from_le_bytes(bytes_at(entry, 12)?),
                    raw_size: u32::from_le_bytes(bytes_at(entry, 16)?),
                    raw_at: u32::from_le_bytes(bytes_at(entry, 20)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            sections,
            headers_size: u32::from_le_bytes(bytes_at(&optional, 60)?),
            directories,
            image_base,
        })
    }

    /// A data directory's address and size, when the image states one.
    #[must_use]
    fn directory(&self, index: usize) -> Option<(u32, u32)> {
        self.directories
            .get(index)
            .copied()
            .filter(|&(rva, size)| rva != 0 && size != 0)
    }

    /// The bytes an image address maps to, all of them or an error.
    fn bytes(&self, read: &mut ReadImage<'_>, rva: u32, size: u32) -> Result<Vec<u8>> {
        let size = usize::try_from(size).context("the table size does not fit")?;
        let bytes = read_at(read, self.file_offset(rva)?, size)?;
        if bytes.len() != size {
            bail!("the table leaves the image");
        }
        Ok(bytes)
    }

    /// The NUL-terminated library name an image address points to.
    fn library(&self, read: &mut ReadImage<'_>, rva: u32) -> Result<String> {
        let raw = read_at(read, self.file_offset(rva)?, NAME_CAP)?;
        c_string(&raw)
    }

    /// An address written the pre-linking way, read back as an image offset.
    fn offset_of_address(&self, address: u32) -> Result<u32> {
        u64::from(address)
            .checked_sub(self.image_base)
            .context("the delay-import address lies below the image base")?
            .try_into()
            .context("the delay-import address lies outside the image")
    }

    /// The file offset holding the bytes an image address maps to.
    fn file_offset(&self, rva: u32) -> Result<usize> {
        if rva < self.headers_size {
            return usize::try_from(rva).context("the address does not fit");
        }
        for section in &self.sections {
            if let Some(at) = section.file_offset(rva)? {
                return Ok(at);
            }
        }
        bail!("the address maps to no section of the image")
    }
}

impl PeSection {
    /// The file offset of an image address when it falls in this
    /// section's raw data.
    fn file_offset(&self, rva: u32) -> Result<Option<usize>> {
        let Some(within) = rva
            .checked_sub(self.address)
            .filter(|&within| within < self.raw_size)
        else {
            return Ok(None);
        };
        let raw_at = self
            .raw_at
            .checked_add(within)
            .context("the section's file range overflows")?;
        Ok(Some(
            usize::try_from(raw_at).context("the file offset does not fit")?,
        ))
    }
}

/// The NUL-terminated string at the start of `bytes`; empty, unterminated
/// or non-printable content marks a malformed image.
fn c_string(bytes: &[u8]) -> Result<String> {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .context("the string is not terminated")?;
    let text = &bytes[..end];
    if text.is_empty() || !text.iter().all(|&byte| (0x20..=0x7e).contains(&byte)) {
        bail!("the name is empty or not plain text");
    }
    Ok(String::from_utf8_lossy(text).into_owned())
}

/// Reads a slice of an image at a file offset.
fn read_at(read: &mut ReadImage<'_>, at: usize, len: usize) -> Result<Vec<u8>> {
    let start = u64::try_from(at).context("the offset does not fit the image's addressing")?;
    read(start, len.min(READ_CAP))
}

/// The `N` bytes of a field at `at`, or an error when the field leaves
/// what was read.
fn bytes_at<const N: usize>(bytes: &[u8], at: usize) -> Result<[u8; N]> {
    bytes
        .get(at..at.saturating_add(N))
        .context("the field leaves the bytes read")?
        .try_into()
        .context("the field is shorter than stated")
}

#[cfg(test)]
#[allow(non_snake_case)]
mod tests {
    use super::*;

    const X86_64: u32 = CPU_TYPE_X86_64;
    const LC_LOAD_WEAK_DYLIB: u32 = 0x8000_0018;
    const LC_ID_DYLIB: u32 = 0x0d;

    /// A 64-bit Mach-O with no sections: the header and the load commands
    /// given as `(command, name)` pairs. A name sits where the format puts
    /// it: a `dylib` command after four more fields, an `rpath` right after
    /// its offset.
    #[allow(clippy::cast_possible_truncation)] // fixture lengths are a few dozen bytes
    fn mach_o(cputype: u32, commands: &[(u32, &str)]) -> Vec<u8> {
        let mut image = Vec::new();
        for word in [
            MACHO_MAGIC_64,
            cputype,
            0,
            2,
            commands.len() as u32,
            0,
            0,
            0,
        ] {
            image.extend_from_slice(&word.to_le_bytes());
        }
        for (command, name) in commands {
            let string_at = if *command == LC_RPATH { 12 } else { 24 };
            let size = (string_at + name.len() + 1).div_ceil(8) * 8;
            for word in [*command, size as u32, string_at as u32] {
                image.extend_from_slice(&word.to_le_bytes());
            }
            image.resize(image.len() + string_at - 12, 0);
            image.extend_from_slice(name.as_bytes());
            image.resize(image.len() + size - string_at - name.len(), 0);
        }
        let size = (image.len() - 32) as u32;
        image[20..24].copy_from_slice(&size.to_le_bytes());
        image
    }

    /// A universal binary: the big-endian header, one 20-byte entry per
    /// slice, then the slices.
    #[allow(clippy::cast_possible_truncation)] // fixture lengths are a few dozen bytes
    fn fat(slices: &[(u32, &[u8])]) -> Vec<u8> {
        let mut image = Vec::new();
        image.extend_from_slice(&FAT_MAGIC.to_be_bytes());
        image.extend_from_slice(&(slices.len() as u32).to_be_bytes());
        image.resize(FAT_HEADER + FAT_ENTRY * slices.len(), 0);
        for (index, (cputype, body)) in slices.iter().enumerate() {
            image.resize((image.len() + 15) & !15, 0);
            let entry = FAT_HEADER + FAT_ENTRY * index;
            for (at, word) in [
                (entry, *cputype),
                (entry + 8, image.len() as u32),
                (entry + 12, body.len() as u32),
            ] {
                image[at..at + 4].copy_from_slice(&word.to_be_bytes());
            }
            image.extend_from_slice(body);
        }
        image
    }

    /// A PE32+ image with one section holding the import directory and the
    /// delay-import directory. `address_based` writes the delay descriptors
    /// the pre-linking way, with addresses instead of offsets.
    #[allow(clippy::cast_possible_truncation)] // fixture lengths are a few dozen bytes
    fn pe(imports: &[&str], delay_imports: &[&str], address_based: bool) -> Vec<u8> {
        const SECTION: u32 = 0x1000;
        fn name_rva(names: &mut Vec<u8>, at: usize, name: &str) -> u32 {
            let rva = at + names.len();
            names.extend_from_slice(name.as_bytes());
            names.push(0);
            rva as u32
        }
        let names_at = SECTION as usize + 20 * (imports.len() + 1) + 32 * (delay_imports.len() + 1);
        let mut data = Vec::new();
        let mut names = Vec::new();
        for name in imports {
            data.extend_from_slice(&[0; 12]);
            data.extend_from_slice(&name_rva(&mut names, names_at, name).to_le_bytes());
            data.extend_from_slice(&0_u32.to_le_bytes());
        }
        data.resize(20 * (imports.len() + 1), 0);
        for name in delay_imports {
            let rva = name_rva(&mut names, names_at, name);
            data.extend_from_slice(&u32::from(!address_based).to_le_bytes());
            data.extend_from_slice(
                &if address_based {
                    rva.wrapping_add(0x1400_0000)
                } else {
                    rva
                }
                .to_le_bytes(),
            );
            data.extend_from_slice(&[0; 24]);
        }
        data.resize(data.len() + 32, 0);
        data.extend_from_slice(&names);

        let mut image = vec![0_u8; 0x200];
        image[0..2].copy_from_slice(b"MZ");
        image[0x3c..0x40].copy_from_slice(&0x40_u32.to_le_bytes());
        image[0x40..0x44].copy_from_slice(b"PE\0\0");
        for (at, word) in [
            (0x44, 0x8664_u16),
            (0x46, 1_u16),
            (0x54, 240_u16),
            (0x56, 0x2022_u16),
        ] {
            image[at..at + 2].copy_from_slice(&word.to_le_bytes());
        }
        image[0x58..0x5a].copy_from_slice(&0x20b_u16.to_le_bytes());
        image[0x58 + 24..0x58 + 32].copy_from_slice(&0x1400_0000_u64.to_le_bytes());
        for (at, word) in [
            (0x58 + 32, 0x1000_u32),
            (0x58 + 36, 0x200_u32),
            (0x58 + 56, 0x2000_u32),
            (0x58 + 60, 0x200_u32),
            (0x58 + 108, 16_u32),
        ] {
            let raw = word.to_le_bytes();
            image[at..at + raw.len()].copy_from_slice(&raw);
        }
        let delay_at = SECTION + 20 * (imports.len() + 1) as u32;
        for (index, (rva, size)) in [
            (1, (SECTION, 20 * (imports.len() + 1) as u32)),
            (13, (delay_at, 32 * (delay_imports.len() + 1) as u32)),
        ] {
            let at = 0x58 + 112 + 8 * index;
            image[at..at + 4].copy_from_slice(&rva.to_le_bytes());
            image[at + 4..at + 8].copy_from_slice(&size.to_le_bytes());
        }
        image[0x148..0x14e].copy_from_slice(b".idata");
        for (at, word) in [
            (0x150, data.len() as u32),
            (0x154, SECTION),
            (0x158, 0x200_u32),
            (0x15c, 0x200_u32),
        ] {
            image[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        image.extend_from_slice(&data);
        image
    }

    fn in_memory(image: &[u8]) -> impl FnMut(u64, usize) -> Result<Vec<u8>> + '_ {
        move |at, len| {
            let start = usize::try_from(at).context("the offset does not fit")?;
            let end = start.saturating_add(len).min(image.len());
            Ok(image.get(start..end).map_or_else(Vec::new, <[u8]>::to_vec))
        }
    }

    fn lane() -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let lane = tmp.path().join("lane");
        std::fs::create_dir_all(&lane).unwrap();
        (tmp, lane)
    }

    #[test]
    fn unit__macho_libraries__lists_what_the_image_loads_and_where_it_looks() {
        let image = mach_o(
            X86_64,
            &[
                (LC_RPATH, "@loader_path"),
                (LC_RPATH, "@executable_path/../Frameworks"),
                (LC_LOAD_DYLIB, "@rpath/libllama.dylib"),
                (LC_LOAD_WEAK_DYLIB, "@rpath/libomp.dylib"),
                (LC_REEXPORT_DYLIB, "/usr/lib/libc++.1.dylib"),
                (LC_ID_DYLIB, "@rpath/libself.dylib"),
                (LC_LOAD_UPWARD_DYLIB, "@rpath/libup.dylib"),
                (LC_LAZY_LOAD_DYLIB, "@rpath/liblazy.dylib"),
            ],
        );
        let libraries = macho_libraries(&mut in_memory(&image)).unwrap();
        assert_eq!(
            libraries.required,
            [
                "@rpath/libllama.dylib",
                "/usr/lib/libc++.1.dylib",
                "@rpath/libup.dylib",
                "@rpath/liblazy.dylib",
            ]
        );
        assert_eq!(
            libraries.rpaths,
            ["@loader_path", "@executable_path/../Frameworks"]
        );
    }

    #[test]
    fn unit__macho_libraries__a_universal_binary_answers_for_this_host() {
        let x86 = mach_o(CPU_TYPE_X86_64, &[(LC_LOAD_DYLIB, "@rpath/libx86.dylib")]);
        let arm = mach_o(CPU_TYPE_ARM64, &[(LC_LOAD_DYLIB, "@rpath/libarm.dylib")]);
        let wanted = match std::env::consts::ARCH {
            "x86_64" => "@rpath/libx86.dylib",
            _ => "@rpath/libarm.dylib",
        };
        for image in [
            fat(&[(CPU_TYPE_X86_64, &x86), (CPU_TYPE_ARM64, &arm)]),
            fat(&[(CPU_TYPE_ARM64, &arm), (CPU_TYPE_X86_64, &x86)]),
        ] {
            let libraries = macho_libraries(&mut in_memory(&image)).unwrap();
            assert_eq!(libraries.required, [wanted]);
        }
    }

    #[test]
    fn unit__macho_libraries__a_file_that_is_not_a_mach_o_or_cannot_be_read_whole_is_an_error() {
        for image in [b"#!/bin/sh\n".to_vec(), mach_o(X86_64, &[]), {
            let mut truncated = mach_o(X86_64, &[(LC_LOAD_DYLIB, "@rpath/libllama.dylib")]);
            truncated[20..24].copy_from_slice(&0xffff_0000_u32.to_le_bytes());
            truncated
        }] {
            assert!(
                macho_libraries(&mut in_memory(&image)).is_err(),
                "{image:?}"
            );
        }
    }

    #[test]
    fn unit__pe_libraries__lists_the_import_and_the_delay_import_names() {
        let image = pe(
            &[
                "ggml.dll",
                "KERNEL32.dll",
                "api-ms-win-crt-runtime-l1-1-0.dll",
            ],
            &["zstd.dll"],
            false,
        );
        assert_eq!(
            pe_libraries(&mut in_memory(&image)).unwrap(),
            [
                "ggml.dll",
                "KERNEL32.dll",
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "zstd.dll"
            ]
        );
    }

    #[test]
    fn unit__pe_libraries__delay_import_names_written_as_addresses_read_through_the_image_base() {
        let image = pe(&["ggml.dll"], &["zstd.dll"], true);
        assert_eq!(
            pe_libraries(&mut in_memory(&image)).unwrap(),
            ["ggml.dll", "zstd.dll"]
        );
    }

    #[test]
    fn unit__pe_libraries__a_file_that_is_not_a_pe_or_cannot_be_read_whole_is_an_error() {
        let mut truncated = pe(&["ggml.dll"], &[], false);
        truncated[0x58 + 112 + 8..0x58 + 112 + 12].copy_from_slice(&0x7fff_0000_u32.to_le_bytes());
        for image in [b"#!/bin/sh\n".to_vec(), mach_o(X86_64, &[]), truncated] {
            assert!(pe_libraries(&mut in_memory(&image)).is_err(), "{image:?}");
        }
        assert_eq!(
            pe_libraries(&mut in_memory(&pe(&[], &[], false))).unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn unit__missing_dylibs__a_library_no_rpath_reaches_is_missing() {
        let (_tmp, lane) = lane();
        let server = lane.join("llama-server");
        let server_image = mach_o(
            X86_64,
            &[
                (LC_RPATH, "@loader_path"),
                (LC_LOAD_DYLIB, "@rpath/libllama.dylib"),
            ],
        );
        std::fs::write(&server, &server_image).unwrap();
        assert_eq!(missing_dylibs(&server), ["@rpath/libllama.dylib"]);
        std::fs::write(
            lane.join("libllama.dylib"),
            mach_o(X86_64, &[(LC_ID_DYLIB, "@rpath/libllama.dylib")]),
        )
        .unwrap();
        assert_eq!(missing_dylibs(&server), Vec::<String>::new());
    }

    #[test]
    fn unit__missing_dylibs__the_dylibs_beside_the_server_are_asked_too() {
        let (tmp, lane) = lane();
        let server = lane.join("llama-server");
        std::fs::write(
            &server,
            mach_o(
                X86_64,
                &[
                    (LC_RPATH, "@loader_path"),
                    (LC_LOAD_DYLIB, "@rpath/libllama.dylib"),
                ],
            ),
        )
        .unwrap();
        let homebrew = tmp.path().join("opt/libomp/lib/libomp.dylib");
        std::fs::write(
            lane.join("libllama.dylib"),
            mach_o(X86_64, &[(LC_LOAD_DYLIB, homebrew.to_str().unwrap())]),
        )
        .unwrap();
        assert_eq!(missing_dylibs(&server), [homebrew.to_str().unwrap()]);
        std::fs::create_dir_all(homebrew.parent().unwrap()).unwrap();
        std::fs::write(&homebrew, mach_o(X86_64, &[])).unwrap();
        assert_eq!(missing_dylibs(&server), Vec::<String>::new());
    }

    #[test]
    fn unit__missing_dylibs__a_system_library_or_a_weak_one_never_counts() {
        let (_tmp, lane) = lane();
        let server = lane.join("llama-server");
        std::fs::write(
            &server,
            mach_o(
                X86_64,
                &[
                    (LC_LOAD_DYLIB, "/usr/lib/libSystem.B.dylib"),
                    (
                        LC_LOAD_DYLIB,
                        "/System/Library/Frameworks/Metal.framework/Versions/A/Metal",
                    ),
                    (LC_LOAD_WEAK_DYLIB, "@rpath/libgone.dylib"),
                ],
            ),
        )
        .unwrap();
        assert_eq!(missing_dylibs(&server), Vec::<String>::new());
    }

    #[test]
    fn unit__missing_dylibs__loader_and_executable_paths_lead_from_the_file_and_the_server() {
        let (_tmp, lane) = lane();
        std::fs::create_dir_all(lane.join("bin")).unwrap();
        let server = lane.join("bin/llama-server");
        std::fs::write(
            &server,
            mach_o(
                X86_64,
                &[
                    (LC_RPATH, "@executable_path/../lib"),
                    (LC_LOAD_DYLIB, "@rpath/libx.dylib"),
                ],
            ),
        )
        .unwrap();
        std::fs::write(
            lane.join("bin/liba.dylib"),
            mach_o(X86_64, &[(LC_LOAD_DYLIB, "@loader_path/../lib/liby.dylib")]),
        )
        .unwrap();
        let liby = "@loader_path/../lib/liby.dylib";
        assert_eq!(missing_dylibs(&server), ["@rpath/libx.dylib", liby]);
        std::fs::create_dir_all(lane.join("lib")).unwrap();
        for name in ["libx.dylib", "liby.dylib"] {
            std::fs::write(lane.join("lib").join(name), mach_o(X86_64, &[])).unwrap();
        }
        assert_eq!(missing_dylibs(&server), Vec::<String>::new());
    }

    #[test]
    fn unit__missing_dylibs__a_server_that_is_not_a_mach_o_answers_nothing() {
        let (_tmp, lane) = lane();
        let server = lane.join("llama-server");
        assert_eq!(missing_dylibs(&server), Vec::<String>::new());
        std::fs::write(&server, b"#!/bin/sh\n").unwrap();
        assert_eq!(missing_dylibs(&server), Vec::<String>::new());
    }

    #[test]
    fn unit__missing_dlls_in__a_dll_outside_the_search_order_is_missing() {
        let (tmp, lane) = lane();
        let server = lane.join("llama-server.exe");
        std::fs::write(
            &server,
            pe(
                &[
                    "ggml.dll",
                    "KERNEL32.dll",
                    "api-ms-win-crt-runtime-l1-1-0.dll",
                ],
                &["zstd.dll"],
                false,
            ),
        )
        .unwrap();
        let system = tmp.path().join("system");
        std::fs::create_dir_all(&system).unwrap();
        assert_eq!(
            missing_dlls_in(&server, std::slice::from_ref(&system), &[]),
            ["ggml.dll", "KERNEL32.dll", "zstd.dll"]
        );
        std::fs::write(system.join("KERNEL32.dll"), pe(&[], &[], false)).unwrap();
        assert_eq!(
            missing_dlls_in(&server, std::slice::from_ref(&system), &[]),
            ["ggml.dll", "zstd.dll"]
        );
        for name in ["ggml.dll", "zstd.dll"] {
            std::fs::write(lane.join(name), pe(&[], &[], false)).unwrap();
        }
        assert_eq!(
            missing_dlls_in(&server, std::slice::from_ref(&system), &[]),
            Vec::<String>::new()
        );
        std::fs::remove_file(system.join("KERNEL32.dll")).unwrap();
        assert_eq!(
            missing_dlls_in(&server, std::slice::from_ref(&system), &[]),
            ["KERNEL32.dll"]
        );
    }

    #[test]
    fn unit__missing_dlls_in__a_dll_in_the_system_directory_on_the_path_or_an_api_set_is_found() {
        let (tmp, lane) = lane();
        let server = lane.join("llama-server.exe");
        std::fs::write(
            &server,
            pe(
                &["foo.dll", "bar.dll", "ext-ms-win-rtcore-ntuser.dll"],
                &[],
                false,
            ),
        )
        .unwrap();
        let system = tmp.path().join("system");
        let path = tmp.path().join("path");
        std::fs::create_dir_all(&system).unwrap();
        std::fs::create_dir_all(&path).unwrap();
        assert_eq!(
            missing_dlls_in(
                &server,
                std::slice::from_ref(&system),
                std::slice::from_ref(&path)
            ),
            ["foo.dll", "bar.dll"]
        );
        std::fs::write(system.join("foo.dll"), pe(&[], &[], false)).unwrap();
        std::fs::write(path.join("bar.dll"), pe(&[], &[], false)).unwrap();
        assert_eq!(
            missing_dlls_in(
                &server,
                std::slice::from_ref(&system),
                std::slice::from_ref(&path)
            ),
            Vec::<String>::new()
        );
    }

    #[test]
    fn unit__missing_dlls_in__the_dlls_beside_the_server_are_asked_too() {
        let (_tmp, lane) = lane();
        let server = lane.join("llama-server.exe");
        std::fs::write(&server, pe(&["ggml.dll"], &[], false)).unwrap();
        std::fs::write(lane.join("ggml.dll"), pe(&["cublas64_12.dll"], &[], false)).unwrap();
        assert_eq!(missing_dlls_in(&server, &[], &[]), ["cublas64_12.dll"]);
    }

    #[test]
    fn unit__missing_dlls_in__a_server_that_is_not_a_pe_answers_nothing() {
        let (_tmp, lane) = lane();
        let server = lane.join("llama-server.exe");
        assert_eq!(missing_dlls_in(&server, &[], &[]), Vec::<String>::new());
        std::fs::write(&server, b"#!/bin/sh\n").unwrap();
        assert_eq!(missing_dlls_in(&server, &[], &[]), Vec::<String>::new());
    }

    #[cfg(windows)]
    #[test]
    fn unit__missing_dll_imports__this_test_binary_finds_every_dll_it_imports() {
        let (system, path) = host_dll_search_dirs().expect("Windows sets SystemRoot");
        let exe = std::env::current_exe().unwrap();
        let imports = missing_dll_imports(&exe, exe.parent().unwrap(), &system, &path).unwrap();
        assert_eq!(imports, Vec::<String>::new());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn unit__missing_dylib_imports__this_test_binary_finds_every_library_it_loads() {
        let exe = std::env::current_exe().unwrap();
        let missing = missing_dylib_imports(&exe, exe.parent().unwrap()).unwrap();
        assert_eq!(missing, Vec::<String>::new());
    }
}
