from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="UU_SmartMicroscopy",
    version="2.0.0",
    packages=find_packages(include=["UU_SmartMicroscopy", "UU_SmartMicroscopy.*"]),
    # trained model of the DMPC controller and the microscope profiles
    package_data={"UU_SmartMicroscopy.Controllers": ["LEXY_Model/*.onnx"],
                  "UU_SmartMicroscopy.configs": ["microscopes.json"]},
    description="Modular Python library to conduct smart microscopy experiments",
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="MIT",
    author="Alfredo Rates, Jakob Schröder, Josiah B. Passmore, Menno T. P. van Laarhoven, "
           "Vincent J. W. Hellebrekers, Ihor Smal, Lukas C. Kapitein",
    author_email="a.ratessoriano@uu.nl",
    url="https://github.com/UU-cellbiology/UU_SmartMicroscopy",
    python_requires=">=3.9",
    install_requires=[
        "numpy<2",          # pinned on the LQR branch, where the controllers were tested
        "scipy",
        "scikit-image",
        "opencv-python",
        "Pillow",
        "tifffile",
        "PyYAML",
        "roifile",          # Fiji ROI sets of multi-position experiments
        "pycromanager",     # Micro-Manager bridge; Micro-Manager itself is installed separately
        "dask",             # pycromanager Dataset.as_array() in the Fiji export
        "control",          # LEXY_SAM (LQR)
        "casadi",           # LEXY_SAM (MPC)
        "do-mpc>=4.6",      # LEXY_SAM (MPC)
    ],
    extras_require={
        # Segment Anything segmentation. For a GPU, install torch from https://pytorch.org first.
        "sam": ["torch", "torchvision", "segment-anything"],
        # DMPC controller of LEXY_SAM (ML model in Controllers/LEXY_Model). The do-mpc fork adds
        # the ONNX operators the model uses (Identity, Div, Gather), which do-mpc on PyPI lacks.
        "dmpc": [
            "onnx",
            "do-mpc @ git+https://github.com/Mennovl1/do-mpc.git@fa0b63d070c6d16b95bc141e67958b10eed2ef91",
        ],
    },
)
