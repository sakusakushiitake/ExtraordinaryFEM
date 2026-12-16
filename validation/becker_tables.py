"""Convert M.M. Becker et al. (2017) CC BY 3.0 Ar supplement from PDF text to SI CSV."""
from pathlib import Path
import hashlib
import re
import sys
import zipfile

import numpy as np

SOURCE="https://iopscience.iop.org/article/10.1088/1361-6595/aa5cce/data"
ARCHIVE_HASH="b6fe70311c4b525f6f53961b55ca4b413a9cb87980509c5910020e92d79c8666"
TABLE=Path(__file__).resolve().parents[1]/"extraordinaryfem/data/argon-becker-2017.csv"


def extract(archive):
    import pymupdf
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest()!=ARCHIVE_HASH:
        raise ValueError("Unexpected supplement")
    with zipfile.ZipFile(archive) as z:
        def read(name,width):
            path="argon_"+name+"-coefficients.dat.pdf"
            with pymupdf.open(stream=z.read(path),filetype="pdf") as doc:
                text="\n".join(page.get_text(sort=True) for page in doc)
            tokens=re.findall(r"[+-]?\d\.\d+e\s*[+-]\d\d",text)
            return np.array([float("".join(v.split())) for v in tokens]).reshape(138,width)
        rate=read("rate",4)
        flux=read("transport",9)
    assert np.all(rate[:,0]==flux[:,0]) and np.all(np.diff(rate[:,0])>0.)
    np.testing.assert_allclose(flux[:,3],flux[:,0]*2./3.,rtol=1e-6)
    np.savetxt(TABLE,np.column_stack((rate,flux[:,1:])),delimiter=",",fmt="%.7e",
               header="energy_eV,k_exc_m3s,k_ion_m3s,k_el_eVm3s,nu_N_m3s,nu_w_N_m3s,xi0_eV,xi2_eV,xiw0_eV,xiw2_eV,ND,Nmu")
    TABLE.write_bytes(TABLE.read_bytes().replace(b"\r\n",b"\n"))
    print(hashlib.sha256(TABLE.read_bytes()).hexdigest())


if __name__=="__main__":extract(sys.argv[1])
