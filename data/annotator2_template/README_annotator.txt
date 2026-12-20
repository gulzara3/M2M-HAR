Second-annotator instructions (M2M, KNOSYS-D-26-28149)

Who: a person other than the author of the first records. Work alone.

1. Use only the official documentation of each dataset: the repository page, the README files in the archive and
   the dataset paper. Links are in the 'documentation' column.
2. Do not open the gold records, the GitHub repository of the study or the manuscript tables while annotating.
3. annotator2_fields.csv: fill the 'value' column only.
   - Use the 'allowed_values' column. Separate list items with a semicolon (;).
   - Write 'none' for the gyroscope unit if the scope has no gyroscope.
   - Leave 'value' empty only if the documentation does not state it. Do not guess and do not look at the data files.
   - Note the sentence or page you used in 'source_quote_or_page'.
   - 'scope_of_this_study' says which part of the dataset is meant. Annotate that part.
4. annotator2_labels.csv: map every raw label to exactly one class from taxonomy.txt (copy the spelling exactly).
   If a second class is also defensible, name it in 'also_defensible'.
5. Do not rename the files or the columns. Save as CSV (UTF-8). Return both files.

Expected effort: about one working day.

Worked example
--------------
The folder 'example' shows two FICTIONAL datasets that are not part of the study: their documentation
(EXAMPLE_documentation.txt) and the two files filled in for them, with a column that explains each choice.
Read it first. It shows the format and the rules, for instance:
  - write the unit in the spelling of 'allowed_values';
  - leave the unit EMPTY when the documentation gives only a sensor range such as +/-2g;
  - write 'none' when there is no gyroscope;
  - map a change of posture to 'transition';
  - use 'also_defensible' when a second class is reasonable.
Do not copy values from the example into the real files.
