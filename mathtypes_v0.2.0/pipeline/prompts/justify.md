## Justify Your Proposed Type(s)/Theorem(s)

You proposed the following new additions to the MathTypes registry:

{{PROPOSALS_BLOCK}}

A human maintainer and an independent LLM reviewer will decide whether to
merge these into the shared registry. Before they do, explain — for EACH
proposal — why no existing type or theorem (or composition of them) in the
current registry could express this step instead. Be concrete: name the
existing types you considered and say specifically why each falls short
(wrong arity, wrong verification strategy, conflates two operations, etc).
If, on reflection, an existing type actually would have worked, say so and
withdraw the proposal.

Output JSON:
```json
{
  "justifications": [
    { "proposal_id": "<the id/theorem_id>", "considered_existing": ["<type_ids you checked>"],
      "why_insufficient": "<concrete reasoning>", "withdraw": false }
  ]
}
```
