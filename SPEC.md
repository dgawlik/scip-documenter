

# scip-documenter

It is a tool that writes api documentation for given project. It works by listing source files and adding:
- file level
- type level
- function/method level
- imporant code level
detailed but understandable comments. The comments should avoid translating code 1:1 they should be synthesized into understandable high level prose.

It has pretty printed and colored terminal console.

It uses `skills/scip-reader/SKILLmd` to query the code dependencies.

# Init 

Run from inside root of the project it looks for the *.scip file. If no file present it quits.

It looks for .git catalog if not present it quits.

Counts source files recursively and gives the size of scip file and asks for accepting. On accept

It creates new branch and does its job on it.

# Loop


It detects the language of the project. Then adds comments per file one by one. 

It lists the file dependencies and fetches them into the context so that the ai have full information for writing comments.

It uses programmatic harness freshly initilized per file. The api key is read from env variable (OpenAI and Google Gemini). 

Harness is fresh per file (can be parallelized). The comments go to single commit per file. 

It prints the progress.

Loops until all files processed.

# Finish 

Summarizes AIC used and exits.
