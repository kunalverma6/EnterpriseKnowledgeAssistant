If Ollama isn't running, start it: ollama serve

Folder Structure :
mkdir app, data, data/raw, data/processed, tests, outputs

New-Item app/__init__.py -ItemType File
New-Item tests/__init__.py -ItemType File
New-Item main.py -ItemType File
New-Item requirements.txt -ItemType File
New-Item .env -ItemType File
New-Item .gitignore -ItemType File

Add all Installed packages into requirements file : pip freeze > requirements.txt

