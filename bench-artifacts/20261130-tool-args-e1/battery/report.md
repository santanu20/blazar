# Tool-calling quality battery

2026-11-30T11:35:36+00:00 | arm gateway | blazar 0.34.3 | commit a449c120 | engine local

## qwen3.5:9b:q4_k_m - 12/13 passed

- PASS | T1 single-call name+args - status=200 calls=['get_weather'] args=[{'city': 'Tokyo'}]
- PASS | T2 pick correct tool of three - status=200 picked=['calculator'] args=[{'expression': '47 * 93'}]
- PASS | T3 tool_choice=required - status=200 calls=1 attempts=1
- PASS | T4 tool_choice dict-form pin - status=200 picked=['get_weather']
- PASS | T5 parallel-call emission (measured) - calls_in_one_turn=2
- PASS | T6 tool result -> grounded answer - status=200 answer='Currently, the weather in Tokyo is 21°C with light rain.[]' attempts=1
- FAIL | T7 strict json_schema output - status=502 budget=256 finish_reason= content=''
- PASS | T8 streaming tool deltas - streams=[['{"city":"Berlin"}']]
- PASS | T9 nested-schema args - status=200 args={'origin': {'city': 'Tokyo', 'country': 'Japan'}, 'passengers': 3, 'class': 'economy'}
- PASS | T10 malformed-args history tolerance - status=200 calls=1 answer='' repair='repaired=1 dropped=0'
- PASS | T11 tool-error recovery - status=200 retry_args=[] answer='There are several cities named Springfield around the world (for example, in the'
- PASS | T12 streaming call assembly - sse_done=True calls=[2qAAIvuCjWHOBlCNnBydmU0VaYZyLbJ0:get_weather({"city":"Osaka"})]
- PASS | L1 tools-vs-no-tools latency (p50 of 3) - with=580ms without=434ms delta=+147ms (prompt-token cost of carrying 3 tool schemas; gateway transport is the same path)

