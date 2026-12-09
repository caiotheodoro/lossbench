# Authoring a third-party LossBench domain or runner

This guide describes the executable extension surface exactly as implemented.
It is an interface contract, not evidence that an authored domain is correct,
externally valid, or scientifically meaningful.

## Versioning and scope

The extension API follows the `lossbench` package version. While the package
is `0.x`, incompatible API changes may occur in a future minor release. This
change adds the registration API without removing one; relative to the first
unreleased implementation of that API, shipped-name collision behavior was
deliberately corrected as described below and in `CHANGELOG.md`. Registration
is process-local Python registration only. LossBench does not scan entry
points, import plugins implicitly, persist registrations, or sandbox
third-party code.

`lossbench.generate.DOMAINS` remains the frozen canonical finance-v1 tuple
`("reconciliation", "payment_repair", "settlement")` for compatibility with
existing measurement code. Use `registered_domains()` for the extension-aware
list; it is sorted deterministically.

## Register a domain

A domain is registered once per process:

```python
from lossbench import register_domain, validate_domain

register_domain(
    "my_domain",
    generator=generate_my_domain_suite,
    verifier=verify_my_domain,
    verifier_name="verifier_my_domain",
)
checks = validate_domain("my_domain", seed=0, n_tasks=3)
```

Names must match `^[a-z][a-z0-9_]*$`. The shipped finance-v1 domains
(`reconciliation`, `payment_repair`, `settlement`) and their verifier names
(`verifier_reconciliation`, `verifier_payment_repair`, `verifier_settlement`)
are already registered when the extension module is imported, before any
public registration call can run. Their collision behavior therefore does not
depend on whether `lossbench.generate` has been imported. The lazy harness
fallback name `verifier_hidden_reconciliation_v0` is reserved as well; it
cannot be claimed through the extension API.

Re-registering the same domain raises `ValueError` unless `replace=True` is
passed explicitly. This includes the shipped finance-v1 domains: replacement
is possible only through that explicit flag, never silently or because of
import order. Verifier names are globally unique: a verifier already owned by
another domain always raises `ValueError`, and a shipped verifier name cannot
be transferred to a different domain even after the shipped domain itself has
been explicitly replaced. Replacement changes the meaning of the domain name,
so results before and after it are not comparable.

The generator must accept these keyword arguments because `generate_suite`
supplies all of them:

```python
def generate_my_domain_suite(
    seed: int,
    n_tasks: int,
    severity_mix: dict[str, float] | None,
    difficulty: tuple[float, float],
    verifier: Callable[[Task, dict[str, Any]], bool],
) -> list[Task]:
    ...
```

For the shipped finance-v1 domains, `severity_mix` and `difficulty` have the
semantics documented on `generate_suite`; a third-party generator receives
them but defines its own semantics for them.

The verifier is a deterministic callable `(Task, dict) -> bool`. Generated
`Task` objects must use the registered domain name in `task.domain` and the
registered verifier string in `task.verifier`. Registration installs a
process-local dispatch module that `EvalHarness` can resolve for that exact
registered string; it does not import arbitrary verifier names. The shipped
finance-v1 verifiers retain the harness's original lazy-import dispatch unless
explicitly replaced with `replace=True`.

`validate_domain` performs only executable contract checks: list return type,
exact task count, `Task` element type, domain/verifier labels, verifier
acceptance of each task's own `gold`, and byte-identical regeneration for the
same seed. It does not prove
that the gold labels, severity assignments, cost model, domain construct, or
verifier are correct.

A verifier-only domain may be registered with `generator=None`; it can be used
for already-constructed tasks but cannot be passed to `generate_suite` or
`validate_domain`.

## Register a runner kind

A runner factory is registered separately and then constructed through the
existing factory API:

```python
from lossbench import register_runner_kind
from lossbench.runners import make_runner

register_runner_kind("my_runner", make_my_runner)
runner = make_runner("my_runner", name="example")
```

The factory receives the keyword arguments passed after the kind name and must
return an object implementing the `ModelRunner` protocol: a `name` attribute
and `decide(prompt, **params) -> RunnerResult`. Registration itself performs
no inference, network access, or validation beyond checking that the factory
is callable; the returned object shape is checked when `make_runner` runs.
`RUNNER_KINDS` remains the built-in tuple `("stub", "openai_compat")`; use
`registered_runner_kinds()` for the sorted extension-aware list.

## Custom cost-profile YAML

Load a file explicitly with:

```python
from lossbench.costs.registry import load_cost_profile_file

profile = load_cost_profile_file("my_costs.yaml")
```

`load_cost_profile` preserves the combined public input form: a bare name such
as `"reconciliation"` is a shipped profile id, while a `pathlib.Path`, a string
containing a path separator, or a string ending in `.yaml`/`.yml` is treated
as a file. Use `load_cost_profile_file` when the meaning must be unambiguous.
Paths are exact: the former accidental extensionless-path behavior (reading
`custom` as `custom.yaml`) is not part of the supported contract.
`list_cost_profiles()` lists shipped ids only, in sorted order.

The YAML schema is exactly `CostProfile`:

- required: `id`, `description`, `severity_costs`
- optional: `version`, `sources`, `escalate_cost`, `judge_cost`,
  `latency_penalty_per_s`, `model_cost_per_1k_out_tokens`
- `severity_costs` must have exactly the keys `LOW`, `MEDIUM`, `HIGH`,
  `CRITICAL`, each a finite nonnegative number
- `sources` entries follow `CostSource`: required `title`, `url`, `date`;
  optional `note`

Loading fails closed with `YamlConfigError` (a `ValueError`) for a missing or
unreadable file, malformed YAML, multiple documents, a non-mapping root,
duplicate keys at any mapping level, unknown top-level or nested model fields,
pydantic schema errors, missing/extra severity keys, or negative/non-finite
severity costs. Diagnostics include the path and use sorted field names where
multiple fields are reported.

The `decide` and `simulate` CLI commands accept exactly one cost source:
`--cost-model ID` or `--cost-model-file PATH`.

## Executable minimal example

`examples/minimal-third-party/toy_domain.py` and
`examples/minimal-third-party/toy_costs.yaml` are exercised by
`tests/test_minimal_third_party_example.py`. The test registers the domain and
runner through the public API, validates and generates the domain, evaluates
five tasks through `EvalHarness` with the network-free deterministic runner,
and loads the custom cost YAML. It makes no network calls and performs no
model inference.

The example is only an interface fixture. Its perfect pass rate is expected
because the runner implements the toy rule directly; it is not a model-quality
or benchmark-validity result.
