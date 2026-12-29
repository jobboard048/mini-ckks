# The mini-ckks toolchain plus PyTorch (CPU) and NumPy, to train the network and
# to check encrypted results against plaintext ones.
FROM mini-ckks-dev
RUN python3 -m venv /opt/train \
 && /opt/train/bin/pip install --no-cache-dir numpy==2.6.0 \
 && /opt/train/bin/pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
