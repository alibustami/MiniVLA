import os

from setuptools import setup, find_packages

with open("requirements.txt") as f:
    REQUIREMENTS = f.read().splitlines()

setup(
    name="Mini-VLA",
    version="0.1.0",
    packages=find_packages(include=["mini_vla", "mini_vla.*"]),
    author="Ali Al-Bustami",
    author_email="abustami@umich.edu",
    install_requires=REQUIREMENTS,
    include_package_data=True,
)