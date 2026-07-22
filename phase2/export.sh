#!/usr/bin/env bash
set -eu
cd phase2
pandoc REPORT.md METHODS.md REVIEW.md AUDIT.md -o NeuroOperator-II.docx --toc --metadata title='NeuroOperator Phase II'
