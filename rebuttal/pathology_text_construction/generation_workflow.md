# Pathology text generation and review

## Reported workflow

1. Histopathology images were provided to GPT in batches for the corresponding categories and magnifications. GPT was asked to summarize visible morphology and search online for relevant pathology literature and resources to help generate candidate descriptions.
2. The descriptions emphasized overall tissue architecture at 5×, regional growth patterns and tissue organization at 10×, and cellular and nuclear morphology at 20×.
3. Three pathologists reviewed category consistency, morphological accuracy, magnification relevance and clarity for distinguishing similar categories. Inaccurate or ambiguous descriptions were revised. Three descriptions were retained per category and magnification.
4. The same texts were encoded separately by the CONCH and PLIP text encoders. Embeddings were averaged and normalized to form the semantic prototypes.

## Templates in the manuscript

- 5× — A 5× H&E-stained [organ] section with [class], showing [overall tissue architecture], [lesion distribution], and [stromal pattern].
- 10× — A 10× H&E-stained [organ] section with [class], showing [growth pattern], [tissue organization], and [regional pathological structures].
- 20× — A 20× H&E-stained [organ] section with [class], showing [cellular morphology], [nuclear features], and [diagnostic microscopic structures].

These are the manuscript's descriptive templates. They are not a verbatim record of the GPT conversation.

## Reconstructed instruction

The following summarizes the reported workflow and must be labeled as a reconstruction if the original instruction is unavailable.

> Review the supplied histopathology images for the specified category and magnification. Summarize the visible morphological characteristics. Search relevant online pathology literature and resources to inform candidate descriptions. Emphasize features relevant to the magnification and distinguish the category from morphologically similar categories where appropriate.

## Details to verify from the original records

Document the image sources and selection criteria, the actual GPT version and search references, and the original instructions if available. Confirm whether the pathologists reviewed independently, how disagreements were resolved and whether agreement was measured. Avoid reporting an agreement statistic without recorded ratings. These details are not established by the prompt JSON files.
