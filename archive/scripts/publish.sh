#!/usr/bin/env bash
set -eu
pandoc docs/REPORT.md METHODS.md docs/REVIEW.md -o archive/exports/NeuroOperator.docx --toc --metadata title="NeuroOperator • Research report and methods"
pandoc docs/GUIDE.md -o archive/exports/Guide.docx --metadata title="NeuroOperator • Teaching guide"
