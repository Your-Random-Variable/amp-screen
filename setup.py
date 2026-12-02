from setuptools import setup, find_packages

setup(
    name="pepgroove",
    version="1.14.0",
    description="PepGroove: CPU-Only Rigid-Conformer Groove Docking and Cross-Target Binding Free-Energy Estimation for Protein-Peptide Complexes",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Ankur Singh",
    url="https://github.com/Your-Random-Variable/amp-screen",
    packages=find_packages(),
    package_data={
        "pepgroove": ["data/*"],
    },
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "gemmi>=0.6.5",
        "rdkit>=2023.09.1",
        "scikit-learn>=1.3.0",
        "biopython>=1.81",
        "torch>=2.0.0",
        "catboost>=1.2.0",
        "lightgbm>=4.0.0",
        "xgboost>=2.0.0",
        "PeptideBuilder>=0.1.1",
        "tqdm>=4.65.0",
        "joblib>=1.3.0",
        "transformers>=4.35.0"
    ],
    extras_require={
        "relaxation": [
            "openbabel-wheel>=3.1.1.20"
        ],
        "legacy": [
            "meeko>=0.5.0"
        ],
        "all": [
            "openbabel-wheel>=3.1.1.20",
            "meeko>=0.5.0"
        ]
    },
    entry_points={
        "console_scripts": [
            "pepgroove = pepgroove.cli:main",
            "amp-screen = pepgroove.cli:main",
            "af-amp-screen = pepgroove.cli:main",
        ],
    },
    license="MIT",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: POSIX :: Linux",
        "Operating System :: MacOS :: MacOS X",
        "Operating System :: Microsoft :: Windows",
    ],
)
