# Rules for this repository

This repository backs a manuscript. Two rules are absolute.

## 1. No AI attribution anywhere

A language model is not an author and is not a contributor. It cannot hold the
accountability that authorship carries. Do not add `Co-Authored-By` trailers,
"Generated with" lines, session links, or any model or vendor name to commit
messages, `CITATION.cff`, the README, source headers, workflows, or the
manuscript's author list or acknowledgements.

Use of a language model is disclosed in the manuscript's Methods section. That
disclosure is the complete and only record of it. Hiding the use would be
equally wrong: disclosure and non-authorship are both required.

A tracked hook at `.githooks/commit-msg` enforces the commit-message half of
this. Enable it once per clone:

    git config core.hooksPath .githooks

## 2. Nothing that lets a clone skip the computation

`out/` holds every intermediate result and is ignored. A fresh clone must run
the pipeline to obtain the numbers. Raw third-party data is documented, never
redistributed.

Add explicit paths to `git add`. Never `git add .`.
