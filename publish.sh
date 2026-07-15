#!/usr/bin/env bash
set -eu
pandoc REPORT.md METHODS.md REVIEW.md -o NeuroOperator.docx --toc --metadata title="NeuroOperator • Research report and methods"
pandoc GUIDE.md -o Guide.docx --metadata title="NeuroOperator • Teaching guide"
