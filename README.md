# ACLA

## Model Command Protocol

Model Command Protocol is the shared collection of tools and workflows that models
use to communicate with the ACLA client. The backend owns the command schemas in
`acla_backend/src/shared/ai/model-command-protocol-registry.ts`.

The AI service retrieves the commands available to a session through the
JWT-authenticated `POST /model-command-protocol` endpoint, using
`{ "session_context": { "session_mode": "live" } }` with an optional `agent_mode`
inside `session_context`. Each command has `name`, `description`, `properties`,
and `required` fields. Client commands continue to use the existing `tool_call`
and `tool_result` WebSocket messages.

The backend and AI service must be updated together because this endpoint replaces
`POST /session-tools`.


## Installation frontend and backend enviornments


### For Mac:


#### Install Mongo DB server
For more detail about [Install MongoDB]

[Install MongoDB]: https://www.mongodb.com/docs/v7.0/tutorial/install-mongodb-on-os-x/ 

1. Install the Xcode command-line tools by running the following command in your macOS Terminal:
      ```
      xcode-select --install
      ```

2. Install Homebrew
    macOS does not include the Homebrew brew package by default.
    Install brew using the official [Homebrew installation instructions]. 

[Homebrew installation instructions]: https://brew.sh/#install

3. Tap the MongoDB Homebrew Tap to download the official Homebrew formula for MongoDB and the Database Tools, by running the following command in your macOS Terminal:
   ```
   brew tap mongodb/brew
   ```
    
4. install MongoDB, run the following command in your macOS Terminal application:
   ```
   brew install mongodb-community@7.0
   ```
   
#### Install MongoDB Compas
Download [MongoDB Compass] for easy database editing:

[MongoDB Compass]: https://www.mongodb.com/products/tools/compass

#### Create New Database
1. Open MongoDB Compass
2. Create a new connection
3. Make Sure the coonection URL has "127.0.0.1" inside
4. Give it any name you want
5. Save and Connect
6. Create a new database by clicking "create database" inside your new connection
7. Name the new database "DBCollections"
   
#### Start Backend
      cd acla_backend
      npm install
      npm start
      
#### Start Frontend
      cd acla_front
      npm install
      npm start


### For Windows:

#### Install MongoDB Compas
Download [MongoDB Compass] for easy database editing:

[MongoDB Compass]: https://www.mongodb.com/products/tools/compass

#### Start Backend
      cd acla_backend
      npm install
      npm start
      
#### Start Frontend
      cd acla_front
      npm install
      npm start

#### Create New Database
1. Open MongoDB Compass
2. Create a new connection
3. Make Sure the coonection URL has "127.0.0.1" inside
4. Give it any name you want
5. Save and Connect
6. Create a new database by clicking "create database" inside your new connection
7. Name the new database "DBCollections"


## Install Desktop Python Application 
### 1. Install Python

Before using Tkinter Designer, you'll need to install Python.  
- [Here is a link to the Python downloads page.](https://www.python.org/downloads)  
- [Here is a helpful guide to installing Python on various operating systems.](https://wiki.python.org/moin/BeginnersGuide/Download)

*Later in this guide, you will use the Package Installer for Python (pip), which may require you to add Python to your system PATH.*

### 2. Running python application prerequisite
      inside desktop_application/build folder
      
      ```
      pip install -r requirements.txt
      ```


## Design Desktop Application Prerequisite
https://github.com/ParthJadhav/Tkinter-Designer/blob/master/docs/instructions.md
### 1. Install Python

Before using Tkinter Designer, you'll need to install Python.  
- [Here is a link to the Python downloads page.](https://www.python.org/downloads)  
- [Here is a helpful guide to installing Python on various operating systems.](https://wiki.python.org/moin/BeginnersGuide/Download)

*Later in this guide, you will use the Package Installer for Python (pip), which may require you to add Python to your system PATH.*

___
<br>

<a id="getting-started-2"></a>

### 2. Install Tkinter Designer

https://github.com/ParthJadhav/Tkinter-Designer/blob/master/docs/instructions.md

*Three options:*

1. `pip install tkdesigner`


2. To run Tkinter Designer from the source code, follow the instructions below.

   1. Download the source files for Tkinter Designer by downloading it manually or using GIT.

      ` git clone https://github.com/ParthJadhav/Tkinter-Designer.git `

   2. Change your working directory to Tkinter Designer.

      `cd Tkinter-Designer`

   3. Install the necessary dependencies by running

      - `pip install -r requirements.txt`
         - In the event that pip doesn't work, also try the following commands:
         - `pip3 install -r requirements.txt`
         - `python -m pip install -r requirements.txt`
         - `python3 -m pip install -r requirements.txt`
         - If this still doesn't work, ensure that Python is added to the PATH.

   This will install all requirements and Tkinter Designer. Before you use Tkinter Designer you need to create a Figma File with the below instructions.

   If you already have created a file then skip to [**Using Tkinter Designer**](#Using-Tkinter-Designer) Section.

___
<br>

<a id="getting-started-3"></a>

### 3. Make a Figma Account

1. In a web browser, navigate to [figma.com](https://www.figma.com/) and click 'Sign up'
2. Enter your information, then verify your email
3. Create a new Figma Design file
4. Get started making your GUI
   - The next section covers required formatting for Tkinter Designer input.
     - [Here is the official Figma tutorial series for beginners.](https://www.youtube.com/watch?v=Cx2dkpBxst8&list=PLXDU_eVOJTx7QHLShNqIXL1Cgbxj7HlN4)
     - [Here is the official Figma YouTube channel.](https://www.youtube.com/c/Figmadesign/featured)
     - [Here is the Figma Help Center.](https://help.figma.com/hc/en-us)

<br><br>

<a id="formatting-1"></a>

### Using Tkinter Designer <small>[[Top](#table-of-contents)]</small>

<a id="using-1"></a>

#### 1. Personal Access Token

1. Log into your Figma account
2. Navigate to Settings
3. In the **Account** tab, scroll down to **Personal access tokens**
4. Enter the name of your access token in the entry form and press <kbd>Enter</kbd>
5. Your personal access token will be created.
   - Copy this token and keep it somewhere safe.
   - **You will not get another chance to copy this token.**

<a id="using-2"></a>

#### 2. Getting your File URL

1. In your Figma design file, click the **Share** button in the top bar, then click on **&#x1f517; Copy link**

<a id="using-cli"></a>





docker compose -f docker-compose.dev.yaml --env-file .dev.env up
docker compose -f docker-compose.prod.yaml --env-file .prod.env up

run in background
docker compose -f docker-compose.dev.yaml --env-file .dev.env up -d
docker compose -f docker-compose.prod.yaml --env-file .prod.env up -d

docker exec -it mongodb_c /bin/bash /backup.sh
docker exec -it mongodb_c /bin/bash /restore.sh

### Separate AI serving and local training

- [`acla_ai_service/`](acla_ai_service/README.md) runs the live API, AI chat/voice, and segment classifier inference on port 8000.
- [`acla_ai_training/`](acla_ai_training/README.md) runs local annotation, dataset preparation, and model training through Streamlit on http://localhost:8501.

Start both containers with the development stack (CPU example):

```bash
docker compose --env-file .dev.env --env-file .env.secrets \
  -f docker-compose.dev.yaml -f docker-compose.cpu.yaml up -d --build
```

Use `docker-compose.nvidia.yaml` or `docker-compose.amd.yaml` for the corresponding GPU configuration. These overrides configure both AI containers. Production runs only `ai_service`.

The training container stays idle until you start the UI manually:

```bash
docker exec -it acla_ai_training_c python3 /app/scripts/open_pipeline_management.py
```

Open http://localhost:8501 after launching it. Press Ctrl+C in the terminal to close the UI.

Training publishes model artifacts to the backend's active model store; serving loads those artifacts at startup. Restart `ai_service` after publishing a replacement model. The existing `ai_models` volume belongs to training, while serving uses `ai_runtime_models`. Telemetry datasets, backups, and pipeline manifests live in `acla_ai_training/storage`, mounted at `/app/storage` in the training container.

Run the backup commands from the training workspace or container.

```bash
# Local, from acla_ai_training/
python scripts/telemetry_storage_backup.py create
python scripts/telemetry_storage_backup.py list
python scripts/telemetry_storage_backup.py restore --latest
python scripts/telemetry_storage_backup.py restore telemetry_json_YYYYMMDD_HHMMSS_mmmmmm.tar.gz

# Docker
docker exec -it acla_ai_training_c python scripts/telemetry_storage_backup.py create
docker exec -it acla_ai_training_c python scripts/telemetry_storage_backup.py list
docker exec -it acla_ai_training_c python scripts/telemetry_storage_backup.py restore --latest
```

Set `TELEMETRY_BACKUP_DIR` to override the backup directory. By default backups
are written beside the telemetry store. Local training defaults to
`acla_ai_training/storage/telemetry_json_backups`, also used by development
Compose. Restore replaces the telemetry datasets and creates a safety backup
first unless `--no-safety-backup` is passed.

install docker: 

sudo yum update -y  
sudo yum install -y docker
sudo systemctl enable docker
sudo systemctl start docker

. Install docker-compose:
sudo curl -L https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m) -o /usr/bin/docker-compose

sudo chmod +x /usr/bin/docker-compose
