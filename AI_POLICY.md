# AI Policy

Synthesizer welcomes the use of AI tools when they genuinely improve a contribution. This policy sets out what we will and will not accept. In short:

> By all means use AI tools to improve your contributions to Synthesizer, but do not expect slop for the sake of contributions to be accepted.

The policy applies to everything submitted to the project: code, tests, documentation, issues, pull request descriptions and review comments.

## You are responsible for your contribution

Whatever tools you use, you are the author of your contribution and you are accountable for it. Before asking anyone else to review it, you must have read, understood and tested every line yourself. If you cannot explain why a change was made, or answer questions about it during review, it is not ready to submit.

Commits must be made by a human, with a meaningful message written by that human describing what the commit changes. Commits made automatically by an AI agent, or with generic or generated messages, will not be accepted.

## Encouraged

- **Using AI to review your own code and text.** Running your changes past an AI reviewer before opening a pull request catches bugs, typos and unclear wording early, and saves everyone time. We highly encourage it.
- **Using AI to help you understand the codebase**, track down a bug, or explore an approach before writing it properly.

## Acceptable, with conditions

**Using AI to generate code or documentation** is acceptable provided that:

- the generated output has been thoroughly reviewed by a human (you) before submission;
- it follows the Synthesizer style described in the [contributing guidelines](docs/CONTRIBUTING.md), and reads as if it belongs in the codebase;
- it is tested, and you have checked the results are physically and numerically correct, not just that the tests pass;
- the change is scoped to what is needed, and nothing more (see below).

## Not acceptable

- **Diff churn.** Changes to unrelated lines, mass reformatting, renames, rewritten comments or "tidying" around the lines that actually needed to change. These bury the real change, make review slower and pollute the history. Pull requests showing this will be closed or sent back.
- **Unreviewed AI output.** Submissions that have clearly not been read or tested by their author, including hallucinated APIs, references or results.
- **Contributions made for the sake of contributing.** We expect contributors to be interested in using and improving Synthesizer. Pull requests or issues generated in bulk to farm GitHub statistics will be closed, and repeat offenders blocked.
- **Autonomous agents acting on the project.** Agents must not open pull requests, open issues or post comments on Synthesizer without a human reviewing and approving each action first.

## Respect reviewers' time

Review is the scarcest resource in an open-source project. A contribution should be worth more to the project than the time it takes to review it.

**If you spent less time writing and verifying your change than it will take us to review it, please think twice before opening a pull request.** Submissions that take us longer to review than they took to generate will not be accepted.

The best ways to make a contribution easier to accept are to keep it small and focused, and to explain clearly in your own words what it does and why.

## Disclosure

If AI tools generated a significant part of a contribution, say so in the pull request description and name the tool(s). Minor assistance, such as autocompletion or spelling and grammar checks, does not need to be disclosed. Disclosure is not a mark against a contribution; it helps reviewers know where to look.

## Licensing

You must have the right to submit your contribution under the Synthesizer [licence](LICENSE.md). You are responsible for ensuring AI-generated content does not reproduce code or text under an incompatible licence.

## Enforcement

Maintainers may close any contribution they judge to break this policy, without a detailed review. We would rather spend our time on contributions from people who care about the project as much as we do.
