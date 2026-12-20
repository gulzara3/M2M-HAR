# Second-annotator pack (blank)

Blank files for an independent second annotation of the nine gold records (reviewer comment 2.R4a).
Instructions for the annotator are in `README_annotator.txt`; `example/` shows two **fictional** datasets filled in.

- `annotator2_fields.csv`: the ten harmonisation fields per dataset, `value` column empty.
- `annotator2_labels.csv`: every raw activity label, to be mapped to one class of `taxonomy.txt`.

The annotator should receive this folder alone, not the repository: the instructions ask them not to look at the
gold records. Filled files are not committed here (`annotator2/` is in `.gitignore`); once a human annotation is
complete, its agreement tables (X13) will be added in a later release.
