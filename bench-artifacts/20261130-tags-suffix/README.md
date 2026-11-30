# /api/tags quant-suffix fix (2026-11-30)

Imported with the suffixed name (the doubling shape): blazar import Qwen3.5-9B-Q4_K_M.gguf --name qwen3.5:9b:q4_k_m --quant Q4_K_M.

Before: /api/tags rendered qwen3.5:9b:q4_k_m:q4_k_m (tags fn always appended :quant).
After: tags_name() appends only when the stored name does not already end with the row's quant (case-insensitive); api-tags.json shows the single-suffix tag.

Coverage: unit__tags_name__never_doubles_the_quant_suffix (4 shapes) + the 4 existing tags pins green (unsuffixed rows byte-identical); full workspace 3910/3910.
Live: daemon 8907 (this instance), engine b12823, blazar 0.34.3 with the fix.
