from setuptools import find_packages, setup
from typing import List

def get_requirements(file_path)-> List[str]:
    requiremts = []
    with open(file_path) as file_obj:
        requiremts = file_obj.readlines()
        return [req.replace("\n","") for req in requiremts]
    


setup(
    name="employee_attrition_prediction",
    version='0.0.1',
    author="Apurva",
    author_email="apurva.souda@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt'),  # Add your package dependencies here
    description="Building a machine learning model to predict employee attrition using various features and data analysis techniques.",
)