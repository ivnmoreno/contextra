# Security Policy

Contextra processes datasets, prompts, retrieved context, generated answers, and benchmark artifacts that may contain sensitive information. Protecting that information and respecting explicitly authorized execution boundaries are important project design principles.

## Supported versions

Security fixes are intended for the current maintained release line and active default branch.

| Version | Support |
| --- | --- |
| `0.2.x` | Maintained release line |
| `0.1.x` | Historical research preview; superseded by `0.2.x` |
| Earlier versions | Not supported |
| Default branch | Active development |

This policy will be updated as the project establishes new maintained release lines. It does not imply that a package has already been published or that every historical patch version will be maintained separately.

## Report a vulnerability

> [!IMPORTANT]
> **Do not report potential security vulnerabilities in public GitHub issues, discussions, or pull requests.** Use a private reporting channel instead.

| Channel | Contact |
| --- | --- |
| Preferred — private vulnerability reporting | [Report a vulnerability on GitHub](https://github.com/ivnmoreno/contextra/security/advisories/new) |
| Alternative — email | [ivnmoreno@gmail.com](mailto:ivnmoreno@gmail.com?subject=Contextra%20Security%20Report) |

If GitHub private vulnerability reporting is unavailable, please use email. Do not send live credentials, confidential corpora, or unnecessary personal data. Redact or replace sensitive material with synthetic examples wherever possible.

### What to include

- A concise description and potential security impact.
- Affected version, commit, and relevant environment or configuration.
- Steps to reproduce, preferably using a minimal synthetic dataset.
- Expected and observed behavior.
- Relevant sanitized logs, traces, or proof of concept, if safe to share.
- Any known mitigations or proposed fixes.
- Whether credentials, local files, dataset contents, or unauthorized network access may be involved.

Incomplete reports are welcome; provide what you know.

## Vulnerability response

The maintainer aims to acknowledge reports as promptly as practicable, assess reproducibility and impact, coordinate remediation, and communicate significant developments through the private reporting channel.

Validated vulnerabilities will be prioritized according to impact, exploitability, and affected users. When appropriate, a fix, mitigation guidance, affected-version information, and a GitHub Security Advisory will be published. Credit may be given with the reporter's consent.

Contextra is an independently maintained open-source project. This policy does not promise a fixed response or remediation SLA, continuous monitoring, or a paid bug bounty.

## Coordinated disclosure and responsible research

Good-faith security research is welcome. Please give the maintainer a reasonable opportunity to investigate and remediate a vulnerability before public disclosure.

- Test only systems and data you own or are explicitly authorized to test.
- Avoid disruption, excessive requests, social engineering, and access to other people's data.
- Stop testing if you encounter secrets or private information; report the issue without collecting or distributing additional sensitive material.
- Use the minimum evidence necessary to demonstrate the vulnerability.

This policy does not grant authorization to test third-party providers or infrastructure, and cannot grant immunity from third-party claims or applicable law.

## Security scope

| Area | Examples |
| --- | --- |
| Credential protection | Exposure in diagnostics, generated artifacts, configuration snapshots, or provider errors. |
| Network authorization | Unauthorized transmission, transport-policy bypass, unsafe redirects, or endpoint validation failures. |
| Data isolation | Leakage of evaluator-only annotations into retrieval or provider inputs. |
| Input and response handling | Unsafe parsing, path traversal, or malformed data leading to security impact. |
| Artifact persistence | Unintended overwriting, unsafe paths, or retention inconsistent with documented settings. |
| Resource handling | Demonstrable denial-of-service risks attributable to Contextra. |

Vulnerabilities solely attributable to external model providers, operating systems, or third-party infrastructure should normally be reported to their respective maintainers. However, a failure of Contextra's own documented security boundaries remains reportable even when an external component is involved.

Ordinary benchmark-quality disagreements, expected model hallucinations, retrieval misses, and theoretical issues without an identifiable security impact are generally not security vulnerabilities. Prompt injection or model behavior that causes a concrete violation of Contextra's security boundaries remains in scope.

## Security-relevant design properties

The M1 implementation includes:

- Explicit authorization requirements for external generation-provider requests.
- HTTPS for remote endpoints, with explicitly authorized loopback-only HTTP exceptions.
- Disabled proxies and rejected redirects in the built-in HTTP transport.
- Bounded responses and sanitized provider error diagnostics.
- Exclusion of configured credential values from effective configuration artifacts and protection against certain credential echoes.
- Separation of evaluator-only annotations from retrieval and generation inputs.
- Explicit controls for retaining complete delivered context.

These are documented safeguards, not a formal security certification. Arbitrary caller-injected Python code is trusted by the caller; Contextra is not a sandbox, a data-loss-prevention system, or a guarantee of prompt-injection immunity.

## Safe usage

> [!CAUTION]
> Benchmark results may contain generated answers, evaluator references, and reconstructable context references. Disabling full-context retention does not anonymize results or make them safe to publish.

Before running or sharing an experiment:

- Verify that the dataset is authorized for the intended provider and purpose.
- Review provider data retention, confidentiality, and applicable regulatory requirements.
- Store credentials in environment variables or a suitable secret-management system, not committed TOML files.
- Verify the endpoint and explicitly authorize only intended network requests.
- Prefer the offline provider when network transmission is unnecessary.
- Restrict access to generated artifacts and review them before sharing or publishing.

## Security advisories

Published advisories, when available, can be found on the [Contextra Security Advisories page](https://github.com/ivnmoreno/contextra/security/advisories).

---

**Contextra — Measure. Compare. Understand.**
