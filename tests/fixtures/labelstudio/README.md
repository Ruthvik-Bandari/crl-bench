Fixtures for the Label Studio import.

- `synthetic_letters.json`: two made-up letters (not real FDA letters) in canonical shape, with the
  silver references the resolver finds in them. The test builds canonical letters from this file,
  so nothing under `data/interim` is touched.
- `real_export.json`: a real Label Studio 1.23.2 export. Made by installing `label-studio` in a
  separate venv, creating a project from `annotation/labelstudio/config.xml` over the REST API,
  importing tasks built by `annotate export-tasks` code from the synthetic letters (with
  predictions), posting annotations, and calling the JSON export endpoint. User ids, emails and
  update metadata were removed afterwards. Annotations were posted through the API in the shape the
  UI writes, not clicked in the browser.
