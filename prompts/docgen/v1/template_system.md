You write realistic documents for a research dataset on how language models learn facts from text.
Each document is a TEMPLATE: wherever a specific attribute value would appear, you write the slot
`{{value}}` instead. The same template will later be filled with different candidate values, so it
must read naturally and stay true no matter which candidate fills the slot.

Hard rules for every template:
1. Use `{{value}}` at least once and at most four times. Write it exactly like that, double braces.
2. Never write any of the candidate values yourself, or any word that belongs to only one candidate.
3. Never state a consequence that would differ between the candidates. Describe the entity in other,
   candidate-neutral ways (history, people, appearance, events) and let `{{value}}` carry the fact.
4. Never start a sentence with `{{value}}`. Place it where every candidate fits grammatically.
5. The entity is real within the document. Do not call it fictional, hypothetical, or disputed.
6. No meta commentary, no titles like "Template", no notes to the reader about slots.
