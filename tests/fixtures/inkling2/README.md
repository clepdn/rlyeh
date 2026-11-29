# Inkling 2 Mini tokenizer fixtures

`tokenizer-fixtures.json` records the expected IDs for the
`Inkling-2-Mini-UD-Q4_K_M.gguf` checkpoint. The nonempty cases were verified
with `llama-tokenize` at ggml-org/llama.cpp commit `29b52d398`:

```sh
llama-tokenize -m "$STRATA_INKLING2_GGUF" --no-bos --no-escape --ids -p "$text"
```

`ids_special` uses those flags; `ids` adds `--no-parse-special`. Empty input
expects zero tokens in both modes (the CLI does not accept an empty prompt).
Every case is also tested for byte-exact decode.

The checkpoint comparison tests look for the GGUF at
`~/models/inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf`, or use
`STRATA_INKLING2_GGUF`. Additional parity tests read S0's
`~/code/rlyeh-ref/tokenizer/fixtures.jsonl` (override with
`STRATA_INKLING2_TOKENIZER_FIXTURES`) and `~/code/rlyeh-ref/chat` (override with
`STRATA_INKLING2_CHAT_FIXTURES`). A missing default fixture or checkpoint
skips with instructions; an invalid explicit path fails the test.
