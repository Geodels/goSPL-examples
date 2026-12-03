#!/bin/bash
# Build the inputs and run the three simulations on 4 processors each, one
# after the other (adjust -np to your machine).
cd "$(dirname "$0")"
python make_inputs.py
for tag in upsub volcanic composition; do
    mpirun -np 4 gospl -i input-$tag.yml > log_$tag.txt 2>&1
    echo "done $tag"
done
