import os
import git
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Set up the environment
# os.environ["GOOGLE_API_KEY"] = "YOUR_GOOGLE_API_KEY"

# Instantiate the language model
llm = ChatGoogleGenerativeAI(model="gemini-pro",
                             verbose=True,
                             temperature=0.5,
                             google_api_key=os.environ.get("GOOGLE_API_KEY"))

# Define the agents
planner = Agent(
    role="Content Planner",
    goal="Plan engaging and factually accurate content on {topic}",
    backstory="You're working on planning a blog article about the topic: {topic}. You collect information that helps the audience learn something new and interesting.",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

writer = Agent(
    role="Content Writer",
    goal="Write insightful and funny content on {topic}",
    backstory="You're working on a blog article about the topic: {topic}. You base your writing on the work of the Content Planner, who provides an outline and relevant context.",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

code_retriever = Agent(
    role="Code Retriever",
    goal="Pull recent code changes from a git repository.",
    backstory="You are a helpful assistant that pulls recent code changes from a git repository.",
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Define the tasks
plan = Task(
    description=(
        "1. Prioritize the latest trends, key players, and noteworthy news on {topic}.\n"
        "2. Identify the target audience, their interests, and pain points.\n"
        "3. Develop a detailed content outline including an introduction, key points, and a regular blog post conclusion.\n"
        "4. Include SEO keywords and ATL and BTL ideas, and reference sources to ensure accuracy."
    ),
    expected_output="A comprehensive content plan document with an outline, audience analysis, SEO keywords, and marketing ideas.",
    agent=planner,
)

write = Task(
    description=(
        "1. Use the content plan to write a blog post on {topic}.\n"
        "2. Incorporate SEO keywords naturally.\n"
        "3. Your writing should be playful, simple, and easily understandable.\n"
        "4. Ensure the post is engaging, informative, and aligned with the brand's voice."
    ),
    expected_output="A well-written blog post in markdown format, ready for publication.",
    agent=writer,
)

# Cloning the repo
repo_url = 'https://github.com/google/generative-ai-docs'
local_path = './repo'
if not os.path.exists(local_path):
    repo = git.Repo.clone_from(repo_url, local_path)
else:
    repo = git.Repo(local_path)


pull_code = Task(
    description=(
        "1. Pull the latest code changes from the git repository."
    ),
    expected_output="The latest code changes from the git repository.",
    agent=code_retriever,
)


# Create the crew
crew = Crew(
    agents=[planner, writer, code_retriever],
    tasks=[plan, write, pull_code],
    process=Process.sequential,
    verbose=2
)

# Execute the crew
result = crew.kickoff(inputs={"topic": "AI in healthcare"})

# Print the result
print(result)