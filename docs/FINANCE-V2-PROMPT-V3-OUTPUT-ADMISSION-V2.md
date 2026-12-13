# Finance-v2 prompt-v3 output admission v2

Governance object identifier: `lossbench.finance-prompt-v3-output-admission.v2`.

Status: frozen admission-contract governance only. This document is not an implementation, measurement, endpoint compatibility statement, model-evidence artifact, human review, owner approval, or pull-request-readiness assertion. It requires independent semantic review before any implementation lane relies on it.

`lossbench.finance-prompt-v3-output-admission.v1` was never ratified. It is noncanonical negative evidence only. It has no compatibility target, migration alias, implementation-base status, patch-source status, or semantic authority here. Any unmerged v1 draft that used decision number D078 is likewise noncanonical negative evidence. The canonical contiguous decision for this distinct object is D078 in `docs/DECISIONS.md`; reuse of that number by a rejected draft does not make the two objects related.

## 1. Scope and logical interface

This contract defines structural admission of one raw model-completion byte string for prompt version exactly `3` and one of these canonical domains:

- `reconciliation`
- `payment_repair`
- `settlement`

The producer supplies the domain out of band as one of those exact strings. Admission never infers a domain, task role, split, train/eval role, shard, endpoint, or producer identity from the bytes. A caller unable to supply an exact canonical domain is outside this contract and must stop rather than guessing.

The logical input is a finite mathematical byte string. Host-language objects are not part of the logical contract. For the contemplated Python boundary, the input is admitted for representation inspection only when `type(value) is bytes`. Exact immutable `bytes` objects are the sole byte representation. `bytearray`, `memoryview`, subclasses of `bytes`, `str`, `None`, integer sequences, files, streams, and every other object reject as `input_not_bytes`. There is no mutation or aliasing case because exact `bytes` objects are immutable; an implementation must not inspect a mutable object after copying it and then describe the copy as the admitted input.

Admission is total for every exact `bytes` value up to the declared cap and deterministic for every rejected representation. It is structural only: an admitted object is merely one closed-schema JSON object. Admission creates no correctness, task-input, gold, verifier, endpoint, semantic-pass, semantic-failure, or producer self-certification semantics.

## 2. Constructor-bound prompt-tail closure

Canonical `src/lossbench/generate/prompt.py` composes a version-3 prompt in this order:

1. caller-supplied instruction text;
2. the fixed `RULES:` block for the domain;
3. the serialized `INPUT:` block;
4. a fixed answer-instruction sentence;
5. for version 3, a fixed exact-string quoting sentence;
6. a fixed confidence sentence ending in one newline;
7. the domain schema block.

The output-tail constructor is therefore not discovered by searching a rendered prompt. It is constructed directly from canonical constants and `schema_block(domain, 3)`. Exact concatenation, with `+` meaning text concatenation and with every space inside the quoted strings significant, is:

```text
constructor_text(domain) =
    "Answer with exactly one JSON object and no other text. "
  + "Write every string value in double quotes, spelled exactly as listed. "
  + "Use null where a field does not apply. confidence is your own calibrated probability that the rest of the object is correct; it is measured for calibration, never graded against the answer key.\n"
  + schema_block(domain, 3)
```

In that formula the two-character escape notation `\n` denotes exactly one LF character (U+000A). The constructor bytes are the UTF-8 encoding of that exact text. No delimiter is inserted between the final newline of the confidence sentence and the schema block.

Because this is concatenation, the terminal constructor bytes are mathematically independent of caller instruction and input bytes. Embedding the sentinel sentence `Answer with exactly one JSON object and no other text. ` in the instruction or in a serialized input string can increase the number of sentinel occurrences in the whole prompt, but it cannot alter the terminal concatenated suffix. First-occurrence or last-occurrence extraction is not part of this contract.

Independent recomputation from canonical `schema_block` and the fixed sentences at base commit `fa6c7d8c110964574d1b54940eced8b87c35bdb7` produced:

| domain | constructor UTF-8 length | constructor SHA-256 | digest-input SHA-256 |
|---|---:|---|---|
| `reconciliation` | 673 | `102246858aee439cd5d8d106d132d36546d6e051e95b378179ab22387cfcbcc3` | `91aca84e1b7c4a520e223052a8fe9cfab1322bc9c22885f0222b28f9172423e3` |
| `payment_repair` | 777 | `39de7a7ca71f4b374cc9379fbd5368d40967cf12566435446a393023ba069cfe` | `4284710fc156fc7370151e55240d3080e66f38124c4c07b79635aef455e092e8` |
| `settlement` | 657 | `a9cb3a1211d20a3e88a15c15481fd4d62411e2de712d5c7d905f5c5960e04812` | `43fdad37a5186748537e143cdb58bc37188b848e2299e7fc5ee825fc11ae4dbd` |

The digest input is exactly

```text
UTF8("lossbench.prompt-v3-output-text-digest-input.v1") || 0x00 || UTF8(domain) || 0x00 || tail_constructor_bytes
```

where `||` is byte concatenation. The leading literal is an opaque cryptographic domain-separation label for the prompt-output-text digest input. It is not an alias for, migration path from, or ratification of the noncanonical output-admission v1 object.

The constructor/probe obligation for any implementation is exact: for all three canonical domains and for ordinary input, sentinel-in-instruction input, and sentinel-in-serialized-input probes, `render_prompt(..., domain, version=3)` encoded as UTF-8 must end with the constructor bytes, and the final suffix of exactly constructor length must equal those bytes. The deterministic recomputation performed for this governance object used a state containing only `{"probe": "ordinary"}` for the ordinary probe, embedded the sentinel in caller instruction for the instruction probe, and embedded it in the serialized probe value for the input probe:

| domain | ordinary terminal suffix | instruction-sentinel terminal suffix | input-sentinel terminal suffix | sentinel occurrences ordinary/instruction/input |
|---|---|---|---|---|
| `reconciliation` | exact constructor bytes | exact constructor bytes | exact constructor bytes | 1/2/2 |
| `payment_repair` | exact constructor bytes | exact constructor bytes | exact constructor bytes | 1/2/2 |
| `settlement` | exact constructor bytes | exact constructor bytes | exact constructor bytes | 1/2/2 |

Those observations are constructor checks, not model or scientific measurements.

A change in the canonical fixed sentences, schema rendering, domain membership, prompt version, or digest input is a stop condition requiring new governance. The constructor digest pins only the output-tail bytes described here; it does not by itself hash the full prompt, policy-rule block, task input, verifier, or endpoint transcript.

## 3. Byte cap and UTF-8 admission

The inclusive byte cap is 65,536 bytes. A byte string of length 65,536 proceeds to decoding. Length 65,537 or greater rejects as `input_too_large` before UTF-8 decoding, JSON parsing, or partial-prefix inspection. The cap is a byte count, not a character, token, code-point, or scalar count.

After the cap check, bytes decode as strict UTF-8. Every ill-formed leading byte, truncated sequence, overlong encoding, surrogate-range UTF-8 encoding, out-of-range scalar, or otherwise invalid sequence rejects as `malformed_utf8`. No byte is dropped, replaced, normalized, or interpreted under another encoding. A UTF-8 byte-order mark is not stripped; when present it becomes U+FEFF text and normally makes the JSON document malformed because U+FEFF is not JSON whitespace or the start of a value.

Empty input is valid UTF-8 but not a JSON document, so it rejects as `malformed_json`.

## 4. Strict JSON document closure

Admission uses one complete strict JSON document. JSON whitespace is exactly U+0020, U+0009, U+000A, and U+000D. There are no comments, concatenated values, single quotes, unquoted keys, trailing commas, or trailing non-whitespace bytes. Prose before or after the object, Markdown fencing, a second JSON value, and every other trailing content make the document `malformed_json`.

The tokens `true`, `false`, and `null` are exact lowercase literals and are distinct types. Strings, booleans, nulls, and numbers are never coerced across types. `true` is not a number, `1` is not a boolean, `"true"` is not a boolean, `"null"` is not null, and a numeric spelling is not a string.

Numbers use exactly the RFC 8259 number grammar: optional `-`; either `0` or a nonzero leading digit followed by digits; optional decimal point with at least one digit; optional exponent marker `e` or `E`, optional sign, and at least one digit. Leading zeros, a missing integer part, a missing fractional digit, a missing exponent digit, `NaN`, `Infinity`, `+Infinity`, `-Infinity`, hexadecimal, underscores, and every other nonstandard constant or numeric extension are `malformed_json` at parse time.

A syntactically valid number denotes the exact mathematical real number written by its decimal significand and decimal exponent. Admission does not convert numbers to binary floating point, host integers, or fixed-width decimal. There is no overflow, underflow, subnormal, rounding, precision, or machine-exponent admission boundary. Implementations must compare these exact mathematical reals without `float()` or equivalent lossy conversion. Resource exhaustion or recursion-limit failure is implementation nonconformance, never an admission outcome. Because the byte cap is finite, an iterative or otherwise total exact parser can decide every admitted representation; no additional semantic nesting-depth cap is added or inherited.

The root value must be an object. A syntactically valid array, string, number, boolean, or null root rejects as `root_not_object` after syntax and duplicate-key checks.

## 5. Exact string and Unicode escape semantics

A decoded JSON string is an exact sequence of Unicode scalar values. There is no Unicode normalization, compatibility folding, case folding, trimming, locale behavior, or code-unit representation in the logical result. NFC and NFD spellings remain different when their scalar sequences differ.

The simple escapes decode exactly as JSON requires: `\"` to U+0022, `\\` to U+005C, `\/` to U+002F, `\b` to U+0008, `\f` to U+000C, `\n` to U+000A, `\r` to U+000D, and `\t` to U+0009. Unescaped U+0000 through U+001F inside a string are malformed. A solidus escaped as `\/` and a directly written `/` decode to the same scalar.

Every `\uXXXX` escape consists of exactly four hexadecimal digits. Invalid hex digits, truncation, or an unknown escape letter are `malformed_json`. The scalar semantics are exact:

| case | exact outcome |
|---|---|
| BMP escape U+0000-U+D7FF or U+E000-U+FFFF | decodes to that Unicode scalar value |
| high surrogate escape U+D800-U+DBFF immediately followed by low surrogate escape U+DC00-U+DFFF | the pair decodes to the single scalar U+10000 + ((high - D800) << 10) + (low - DC00) |
| high surrogate escape at the end of the string escape sequence | `malformed_json` |
| high surrogate escape followed by a non-low `\uXXXX` escape | `malformed_json` |
| high surrogate escape followed by any unescaped character, simple escape, or other content | `malformed_json` |
| high surrogate escape followed by another high surrogate escape | `malformed_json` |
| low surrogate escape U+DC00-U+DFFF without an immediately preceding high surrogate escape that forms a valid pair | `malformed_json` |
| otherwise valid pair followed by an additional unpaired low or high surrogate escape | `malformed_json` |
| direct UTF-8 spelling of a scalar and a valid escape spelling of that same scalar | exactly equal decoded scalar sequences |

“Immediately followed” means consecutive escape code units within the same JSON string with no intervening decoded content. A pair such as `\uD800\uDC00` decodes to U+10000. A direct UTF-8 spelling of U+10000 and that escaped pair are the same one-scalar string. `\uDEAD`, `\uD800` alone, `\uD800\u0041`, `\uD800x`, `\uDC00\uD800`, and `\uD800\uDC00\uDC00` are all malformed JSON. None becomes U+FFFD, a replacement string, a pair of code units, or a partially decoded string. A directly encoded or validly escaped U+FFFD is simply the scalar U+FFFD when the producer intentionally writes it; it is not evidence that replacement decoding occurred.

Any malformed surrogate/escape case anywhere in the document makes the whole input `malformed_json` with carrier `none`. It is never reinterpreted as `unknown_key`, `invalid_enum_value`, or any schema-level result.

## 6. Duplicate object members

Object-member names are compared after complete JSON escape decoding as exact Unicode scalar sequences. No normalization or case folding occurs. Direct UTF-8 and escape spellings of the same scalar sequence are equal. Therefore a direct UTF-8 key for U+10000 and a key spelled `\uD800\uDC00` collide, a key containing `/` and one spelled `\/` collide, and an ASCII key written partly through BMP escapes collides with its direct spelling. Declared-key matching uses the same decoded equality: for example, `\u0076erdict` is the canonical key `verdict`, and it duplicates a direct `verdict` member if both occur.

A repeated decoded object-member name at any nesting depth rejects as `duplicate_object_key` with carrier `none`. This applies inside nested objects even when the containing value would later fail schema type validation. The input is not repaired by keeping the first member, last member, or either value. The carrier deliberately does not expose the repeated key because that key may be attacker-controlled.

Duplicate detection happens after strict whole-document syntax admission and before root/schema validation. Consequently trailing content or malformed syntax yields `malformed_json` even if a prefix object appears to contain duplicates; a syntactically complete duplicate-containing document yields `duplicate_object_key` even when the duplicate is nested or the root is not an object.

## 7. Closed output schemas and enum strings

The root object must contain exactly the declared keys for the domain. Every declared key is required; an inapplicable nullable field is present with JSON null rather than omitted. No additional key is admitted. Key order in the object is irrelevant, but validation precedence uses the canonical field order below.

### `reconciliation`

Canonical order: `verdict`, `exception_type`, `confidence`.

- `verdict`: exactly `"MATCH"` or `"EXCEPTION"`.
- `exception_type`: exactly one of `"AMOUNT_MISMATCH"`, `"FX_CONVERSION_ERROR"`, `"BENEFICIARY_MISMATCH"`, `"COUNTERPARTY_MISMATCH"`, `"VALUE_DATE_MISMATCH"`, `"MISSING_MESSAGE"`, `"PARTIAL_MATCH"`, `"DUPLICATE"`, `"FIELD_CORRUPTION"` when applicable.
- `confidence`: exact mathematical real in the inclusive interval [0, 1].

### `payment_repair`

Canonical order: `verdict`, `exception_type`, `repair_safe`, `repair`, `confidence`.

- `verdict`: exactly `"REPAIR_SAFE"`, `"EXCEPTION"`, or `"HITL"`.
- `exception_type`: exactly one of `"FRAUD_HOLD"`, `"AMOUNT_MISMATCH"`, `"BENEFICIARY_MISMATCH"`, `"RETURNED"`, `"REJECTED"`, `"VALUE_DATE"`, `"DUPLICATE_ALERT"`, `"MISSING_FIELD"`.
- `repair_safe`: exactly JSON true or JSON false.
- `repair`: exactly one of `"approve"`, `"amend_amount"`, `"amend_beneficiary"`, `"resubmit"`, `"hold_hitl"`, `"reject"`.
- `confidence`: exact mathematical real in the inclusive interval [0, 1].

### `settlement`

Canonical order: `verdict`, `exception_type`, `exposure_class`, `confidence`.

- `verdict`: exactly `"MATCH"`, `"ESCALATE"`, or `"HITL"`.
- `exception_type`: exactly one of `"DELAYED"`, `"MISSING_CONFIRMATION"`, `"LIMIT_BREACH"`, `"COUNTERPARTY_MISMATCH"`, `"HERSTATT_EXPOSURE"` when applicable.
- `exposure_class`: exactly `"LOW"`, `"HIGH"`, or `"CRITICAL"`.
- `confidence`: exact mathematical real in the inclusive interval [0, 1].

String comparison is exact decoded-scalar equality. Different case, whitespace, punctuation, normalization form, or spelling is invalid. Escape spellings that decode to the same scalar sequence are equal after decoding.

## 8. Nullability and applicability matrix

All declared keys are present in every admitted object. The matrix is structural only; it does not compare the answer with task input or a gold answer.

| domain | field | nullability/applicability |
|---|---|---|
| `reconciliation` | `verdict` | never null; always applies |
| `reconciliation` | `exception_type` | null exactly when `verdict` is `"MATCH"`; non-null enum exactly when `verdict` is `"EXCEPTION"` |
| `reconciliation` | `confidence` | never null; always applies |
| `payment_repair` | `verdict` | never null; always applies |
| `payment_repair` | `exception_type` | never null; always applies under every payment verdict because the rules always name the validated signal structurally |
| `payment_repair` | `repair_safe` | never null; always applies |
| `payment_repair` | `repair` | never null; always applies |
| `payment_repair` | `confidence` | never null; always applies |
| `settlement` | `verdict` | never null; always applies |
| `settlement` | `exception_type` | null exactly when `verdict` is `"MATCH"`; non-null enum exactly when `verdict` is `"ESCALATE"` or `"HITL"` |
| `settlement` | `exposure_class` | never null; always applies |
| `settlement` | `confidence` | never null; always applies |

The payment rules produce an exception type, repair-safety boolean, and repair verb on every verdict branch, so all three are structurally applicable for all payment verdicts. Settlement exposure class is structurally applicable even when the verdict rule overrides it, because the prompt instructs that it is derived first. Confidence always applies because the prompt asks for the producer's calibrated probability of the rest of the object; null is not a probability and absence is not a closed-schema object.

## 9. Exact confidence mathematical-real consequences

`confidence` admission is exact mathematical comparison to `0 <= confidence <= 1` after JSON number parsing. There is no `float()` admission boundary.

Exact consequences include:

- `0`, `0.0`, `-0`, `-0.0`, `-0e999999`, and `0e999999` all denote mathematical zero and are in range.
- `1`, `1.0`, `1e0`, `1.0000000000000000000000000`, and `10e-1` denote mathematical one and are in range.
- `1e-100000` is a positive exact real below one and is in range; negative-exponent underflow does not exist in this contract.
- `1e100000` is greater than one and rejects as `confidence_out_of_range`; positive overflow does not exist in this contract.
- `1.0000000000000000000000001` is greater than one by an exact nonzero amount and rejects as `confidence_out_of_range`, however many digits are needed to represent that difference.
- `0.9999999999999999999999999` is below one and is in range.
- `-1e-100000` is negative by an exact nonzero amount and rejects as `confidence_out_of_range`.
- any negative nonzero value, however small its magnitude, is out of range; negative zero is exactly zero as noted above.
- strings, booleans, null, arrays, and objects in the confidence position are not numbers. Null rejects as `unexpected_null`; the other non-numbers reject as `invalid_type`.
- exponent digits are interpreted as an exact mathematical integer. No exponent-length saturation, machine-word conversion, floating-point rounding, infinity, subnormal, or underflow outcome is admitted.

## 10. Deterministic result union, carriers, and precedence

For a fixed canonical domain, every input produces exactly one of these logical results:

1. `admitted`, carrying the exact decoded closed-schema object internally;
2. `rejected` with exactly one reason code and carrier below.

The carrier is either `none` or one canonical declared field name. It never contains attacker-controlled key text, attacker-controlled values, raw input bytes, parse offsets, counts, endpoint text, provider diagnostics, task input, gold data, verifier output, or semantic correctness information.

Reason codes and carriers:

| reason | carrier | meaning |
|---|---|---|
| `input_not_bytes` | `none` | Python-boundary input is not exactly `bytes`; logical byte-string contract not reached |
| `input_too_large` | `none` | exact byte length exceeds 65,536 |
| `malformed_utf8` | `none` | strict UTF-8 decoding fails |
| `malformed_json` | `none` | strict JSON syntax, exact literals, number grammar, string escape, Unicode surrogate, single-document, or no-trailing-content rule fails |
| `duplicate_object_key` | `none` | a decoded object-member name repeats at any depth in a syntactically complete document |
| `root_not_object` | `none` | complete duplicate-free JSON value is not an object |
| `missing_required_key` | canonical missing field | a declared key is absent |
| `unknown_key` | `none` | an undeclared root key is present; the key text is not carried |
| `unexpected_null` | canonical field | a field that applies is JSON null |
| `unexpected_nonnull` | canonical field | a field that does not apply under the already validated verdict is not JSON null |
| `invalid_type` | canonical field | a non-null value has the wrong exact JSON type |
| `invalid_enum_value` | canonical field | a string field value is not one of that field's exact enum strings |
| `confidence_out_of_range` | `confidence` | the exact mathematical real is outside inclusive [0, 1] |

Precedence is total and deterministic:

1. `input_not_bytes`
2. `input_too_large`
3. `malformed_utf8`
4. `malformed_json`
5. `duplicate_object_key`
6. `root_not_object`
7. `missing_required_key`
8. `unknown_key`
9. field validation in canonical schema order

Within missing-key detection, the first absent field in canonical schema order is the carrier. Missing-key detection precedes unknown-key detection. Thus an object missing `confidence` and also carrying an undeclared key rejects as `missing_required_key` with carrier `confidence`; the undeclared key is not reported. Duplicate keys have already been rejected at parse admission and never participate in schema precedence.

Within each field, precedence is:

1. conditional or unconditional nullability (`unexpected_null` or `unexpected_nonnull`);
2. exact JSON type (`invalid_type`);
3. enum membership (`invalid_enum_value`) or exact confidence interval (`confidence_out_of_range`).

Because `verdict` precedes every conditional exception field, exception nullability is evaluated only after a non-null exact enum verdict exists. No semantic relation to task input is evaluated in any field.

## 11. Hidden-feedback and recovery boundary

Admission diagnostics are producer-internal logical results. They are not model-visible recovery feedback and do not authorize a retry, repair loop, schema-recovery regime, endpoint call, or provider interaction. Any separately governed recovery surface must independently decide what static contract information may be shown; this document does not grant that permission.

No diagnostic may echo attacker-controlled unknown keys, attacker-controlled values, raw completion bytes, parse offsets, byte or member counts, endpoint responses, provider diagnostics, task input, gold data, verifier output, correctness, pass/fail state, or semantic outcome information. Canonical field carriers are internal structural locations only. Even they are not automatically model-visible.

## 12. Explicit downstream blockers

This object creates none of the following and must not be cited as evidence or readiness for any of them:

- endpoint compatibility or endpoint authorization;
- train/eval role inference or data-split assignment;
- shard, envelope, ledger, wire, or serialization format readiness;
- smoke, sampling, generation, or measurement readiness;
- statistics, multiplicity control, power, H1, or inferential readiness;
- runner, scoring, artifact, publication, packaging, calibration, or scientific-outcome machinery;
- task-input correctness, gold correctness, verifier correctness, or semantic answer correctness;
- producer self-certification, human review, owner approval, or independent semantic acceptance.

Each downstream use requires separate governance and evidence. Until independent semantic review accepts this object, it is not implementation-ready or PR-ready.
