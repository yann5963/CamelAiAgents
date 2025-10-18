import os
import shutil
import subprocess
from pathlib import Path
from dotenv import load_dotenv

from camel.agents import ChatAgent
from camel.messages import BaseMessage
from camel.prompts import TextPrompt
from camel.types import ModelPlatformType
from camel.models import ModelFactory
from camel.models.base_model import BaseModelBackend

# Charger les variables d'environnement
load_dotenv()

# --- Configuration des modèles et de l'API ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError(
        "La clé API OpenRouter n'est pas définie. "
        "Veuillez la définir dans un fichier .env."
    )

# Noms des modèles
MODEL_CODER_NAME = "qwen/qwen-2.5-coder-32b-instruct:free"
MODEL_ANALYST_NAME = "mistralai/mistral-small-3.2-24b-instruct:free"


# --- Fonctions Utilitaires ---
def cloner_depot(repo_url: str) -> Path:
    """Clone un dépôt GitHub dans un dossier temporaire."""
    temp_dir = Path("temp_repo")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    print(f"Clonage de {repo_url} dans {temp_dir}...")
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(temp_dir)], check=True
    )
    print("Clonage terminé.")
    return temp_dir


def lister_fichiers(repo_path: Path) -> str:
    """Liste les fichiers du dépôt de manière structurée."""
    file_list = []
    for path in sorted(repo_path.rglob("*")):
        if path.is_file():
            if ".git" in str(path) or "__pycache__" in str(path):
                continue
            file_list.append(str(path.relative_to(repo_path)))
    return "\n".join(file_list)


# --- Définition des Agents ---
class Society:
    """Orchestre la collaboration entre les agents."""

    def __init__(
        self,
        repo_url: str,
        coder_model: BaseModelBackend,
        analyst_model: BaseModelBackend,
    ):
        self.repo_url = repo_url
        self.coder_model = coder_model
        self.analyst_model = analyst_model
        self.repo_path = None
        self.dossier_technique = ""

    def run(self):
        """Exécute le workflow d'analyse."""
        print("--- Début de l'analyse du dépôt ---")

        self.repo_path = cloner_depot(self.repo_url)
        file_structure = lister_fichiers(self.repo_path)

        analyse_initiale = self.run_search_agent(file_structure)
        self.dossier_technique += "## 1. Analyse Initiale\n\n"
        self.dossier_technique += analyse_initiale + "\n\n"
        print("\n--- Analyse initiale terminée ---")

        critique = self.run_critic_agent(analyse_initiale)
        self.dossier_technique += "## 2. Critique et Améliorations\n\n"
        self.dossier_technique += critique + "\n\n"
        print("--- Critique terminée ---")

        graphe = self.run_knowledge_graph_agent(analyse_initiale)
        self.dossier_technique += "## 3. Graphe de Dépendances\n\n"
        self.dossier_technique += f"```mermaid\n{graphe}\n```\n"
        print("--- Graphe de connaissances généré ---")

        self.sauvegarder_dossier()

        print(f"\nNettoyage du dossier temporaire : {self.repo_path}")
        shutil.rmtree(self.repo_path)
        print("--- Analyse terminée. ---")

    def run_search_agent(self, file_structure: str) -> str:
        """Agent pour extraire les fonctionnalités clés."""
        prompt = TextPrompt(
            "Tu es un expert en ingénierie logicielle. Analyse la structure "
            "de fichiers suivante d'un dépôt GitHub et extrais les "
            "fonctionnalités principales, le langage, le framework, et les "
            "fichiers de configuration clés.\n\n"
            f"Fichiers:\n{file_structure}"
        )
        agent = ChatAgent(
            system_message=BaseMessage.make_assistant_message(
                role_name="SearchAgent", content=prompt
            ),
            model=self.coder_model,
        )
        response = agent.step(
            BaseMessage.make_user_message(
                role_name="User", content="Analyse la structure fournie."
            )
        )
        return response.msg.content

    def run_critic_agent(self, analyse: str) -> str:
        """Agent pour critiquer et suggérer des améliorations."""
        prompt = TextPrompt(
            "Tu es un auditeur de code senior. Relis cette analyse de "
            "dépôt, évalue sa pertinence, soulève des questions critiques "
            "et suggère des points spécifiques à vérifier dans le code.\n\n"
            f"Analyse initiale:\n{analyse}"
        )
        agent = ChatAgent(
            system_message=BaseMessage.make_assistant_message(
                role_name="CriticAgent", content=prompt
            ),
            model=self.analyst_model,
        )
        response = agent.step(
            BaseMessage.make_user_message(
                role_name="User", content="Critique cette analyse."
            )
        )
        return response.msg.content

    def run_knowledge_graph_agent(self, analyse: str) -> str:
        """Agent pour générer un graphe de dépendances."""
        prompt = TextPrompt(
            "Tu es un spécialiste de la visualisation de données. Crée un "
            "graphe de dépendances au format Mermaid.js (`graph TD`) à "
            "partir de l'analyse de projet suivante. Ne produis que le code "
            "Mermaid.\n\n"
            f"Analyse du projet:\n{analyse}\n\n"
            "Exemple de sortie:\n"
            "graph TD\n"
            "    A[Module A] --> B(Module B)\n"
            "    A --> C{{Configuration}}\n"
            "    B --> D{{Base de données}}"
        )
        agent = ChatAgent(
            system_message=BaseMessage.make_assistant_message(
                role_name="KnowledgeGraphAgent", content=prompt
            ),
            model=self.coder_model,
        )
        response = agent.step(
            BaseMessage.make_user_message(
                role_name="User", content="Crée le graphe Mermaid.js."
            )
        )
        content = response.msg.content
        if "```mermaid" in content:
            content = content.split("```mermaid")[1].split("```")[0].strip()
        return content

    def sauvegarder_dossier(self):
        with open("dossier_technique.md", "w", encoding="utf-8") as f:
            f.write(f"# Dossier Technique : {self.repo_url}\n\n")
            f.write(self.dossier_technique)
        print("\nDossier sauvegardé dans 'dossier_technique.md'")


# --- Point d'Entrée ---
if __name__ == "__main__":
    # Demander l'URL du dépôt à l'utilisateur
    repo_url_input = input(
        "Bonjour ! Veuillez entrer l'URL du dépôt GitHub à analyser : "
    )
    print(f"Analyse du dépôt : {repo_url_input}")

    # Création explicite des backends de modèle
    print("Initialisation des modèles OpenRouter...")
    coder_model_backend = ModelFactory.create(
        model_platform=ModelPlatformType.OPENROUTER,
        model_type=MODEL_CODER_NAME,
        api_key=OPENROUTER_API_KEY,
        url="https://openrouter.ai/api/v1",
    )
    analyst_model_backend = ModelFactory.create(
        model_platform=ModelPlatformType.OPENROUTER,
        model_type=MODEL_ANALYST_NAME,
        api_key=OPENROUTER_API_KEY,
        url="https://openrouter.ai/api/v1",
    )
    print("Modèles initialisés.")

    if repo_url_input:
        society = Society(
            repo_url=repo_url_input,
            coder_model=coder_model_backend,
            analyst_model=analyst_model_backend,
        )
        society.run()
    else:
        print("URL non valide.")
