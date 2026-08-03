Agent-assisted workflows
========================

CARWatch includes repository-local skills for coding agents and language models.
They provide a compact, task-specific explanation of the study data model and
public API. They do not replace researcher review: raw-log decisions remain
explicit and the final conversion remains a separate strict step.

Available skills
----------------

``skills/carwatch-study-workflow``
    Use for participant folders, raw logs, registrations, conversion issues,
    manual diaries, and final Study Results.

``skills/carwatch-saliva-analysis``
    Use for laboratory data, saliva merging, compliance filtering, response
    features, and plots.

``skills/carwatch-package-development``
    Use for changes to this repository, including tests, examples, and docs.

``AGENTS.md`` points coding agents at these skills. For an agent platform that
uses explicit skills, provide the relevant ``SKILL.md`` path or copy its folder
into that platform's skill directory.

Working with study data
-----------------------

Give the agent the intended inputs, the desired output, and the task boundary.
Use the skill name directly where the platform supports ``$skill-name``:

.. code-block:: text

    Use $carwatch-study-workflow. Load the participant folders below logs/,
    create an advisory conversion report, and do not apply its default
    decisions. Summarize unresolved issues and preserve raw-log provenance.

For a researcher-reviewed final conversion:

.. code-block:: text

    Use $carwatch-study-workflow. Apply this edited issue report and manual
    diary to the original raw logs with errors="raise". Save complete Study
    Results and report any remaining unresolved issues.

For laboratory data:

.. code-block:: text

    Use $carwatch-saliva-analysis. The laboratory table is indexed by
    participant, canonical day, and sample position. Merge cortisol with swap
    correction, remove non-compliant days, and calculate features from actual
    CARWatch sampling times.

Do not ask an agent to infer protocol order from sample labels or source file
names. Supply a protocol manifest when a cohort order cannot be determined
from registration metadata.

Working on the package
----------------------

Use the package-development skill for a narrow implementation request:

.. code-block:: text

    Use $carwatch-package-development. Add a public plotting option without
    changing the canonical wide Study Results schema. Add focused tests,
    update the API docstring and guide, then run the relevant validation.

The skill instructs agents to retain public data contracts, avoid silent
raw-log changes, and distinguish completed validation from unexecuted checks.
