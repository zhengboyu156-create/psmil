# Pathology text construction and reviewer responses

## Reviewer mapping

| Reviewer | Concern | Material here | Remaining work |
|---|---|---|---|
| R4, Comment 2 | Prompts, validation criteria, agreement, disagreement resolution | Response draft, workflow and archived descriptions | Confirm independent review, agreement and actual dispute resolution from records. |
| R6, Comment 5 | Construction and expert validation, independent review and disagreements | Response draft and workflow | Document the actual review procedure and disagreement handling. |
| R5, final reproducibility comment | Generation prompts and three reviewed descriptions per category and magnification | Eight actual-run JSON files and workflow | The exact original GPT instructions were not recovered here. Code, splits and Figure 3 pooling require separate responses. |
| R3, generalization comment | Complete magnification-specific descriptions and construction/validation | Eight JSON files and workflow | External validation is a separate request. |

R6 Comment 6 asks about sensitivity to wording. These files do not establish sensitivity or robustness. Address that comment separately with evidence or a transparent discussion.

## Files

- `reviewer_responses.md` contains English drafts and Chinese guidance.
- `generation_workflow.md` distinguishes the reported workflow, manuscript templates and a reconstructed instruction.
- `actual_run_prompts/` contains the eight archived JSON files copied byte-for-byte from the source commit. These are the original experiment inputs identified by the manuscript owner, not the later template-aligned drafts.
- `source_manifest.json` records the source commit and SHA-256 hashes.

The same pathology text is used for CONCH and PLIP within each dataset. Their respective text encoders produce their own embeddings. The files contain three descriptions per category and magnification.
