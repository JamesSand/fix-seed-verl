# create env (mamba preferred if available)
mamba env create -f environment.yml || conda env create -f environment.yml
conda activate best168

# pip extras (if present)
pip install -r requirements-pip.txt