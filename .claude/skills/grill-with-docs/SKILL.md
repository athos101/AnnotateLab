---
name: grill-with-docs
description: A relentless interview to sharpen a plan or design, producing an ADR and a glossary as it goes. Use when the user says "grill me", "grill this plan/design", or invokes /grill-with-docs.
disable-model-invocation: true
---

Run a rigorous, adversarial interview on whatever plan or design the user brings, and leave behind two durable docs: an ADR and a glossary entry. This is a manual, user-invoked skill — don't self-trigger it.

## 1. Establish the subject

Ask the user, in one message, what is being grilled (a plan, a design doc, an approach already discussed in this conversation) and what decision it's meant to settle. If it's already clear from context, restate it back for confirmation before continuing.

## 2. Interview loop

Go one question at a time — never a checklist dump. Wait for the answer before asking the next question. Push on:

- **Assumptions**: what does this rely on that hasn't been verified?
- **Alternatives**: what else was considered, and why was it rejected?
- **Failure modes**: what breaks this, and how would you notice?
- **Edge cases**: the smallest and largest inputs/loads/users it must handle.
- **Reversibility**: how expensive is it to undo this decision later?
- **Ownership**: who is accountable when this goes wrong in production?
- **Done-when**: what observable signal proves this decision was correct?

Keep pushing on a weak or hand-wavy answer instead of moving on — that's the "relentless" part. Stop the interview when answers stop changing the decision, not on a fixed question count.

## 3. Write the ADR

Once the interview converges, write an ADR capturing what was decided:

- Location: `docs/adr/NNNN-short-title.md` (zero-padded, next available number; create `docs/adr/` if absent).
- Sections: `Status`, `Context`, `Decision`, `Consequences`, `Alternatives Considered` (pull straight from the interview answers — don't invent content the user didn't say).
- Keep it short: this is a record of the conversation's conclusion, not a new essay.

## 4. Update the glossary

- Location: `docs/glossary.md` (create if absent, alphabetical entries as `**Term**: definition`).
- Add or tighten any domain term that came up during the interview and wasn't already precisely defined.
- Don't add terms that are just generic engineering vocabulary — only project/domain-specific ones.

## 5. Close out

Summarize in the chat: the decision reached, the ADR file path, and any glossary terms added. Don't repeat the full ADR text — the user can open the file.