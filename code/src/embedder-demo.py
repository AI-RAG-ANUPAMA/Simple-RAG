
from langchain.schema import Document
from embedder import Embedder
import os
from dotenv import load_dotenv

load_dotenv()

print("✅ Script started")

# Step 1: Create sample documents with metadata
docs = [Document(metadata={'id': '8c2e56296ddb7b441238ff06cfa9b38204aca9e27371386689b1fa4643cdfbff', 'url': 'https://support.wix.com/en/article/google-workspace-setting-up-additional-workspace-users-from-wix', 'title': 'Google Workspace: Setting Up Additional Workspace Users from Wix', 'article_type': 'article'}, page_content="Google Workspace: Setting Up Additional Workspace Users from Wix\nManage your incoming emails by setting up additional business email addresses for different parts of your company.If you own a company called Clothes by Wix, for example, and have the domain name clothesbywix.com, you can create more business emails for the different departments: \xa0info@clothesbywix.com, contact@clothesbywix.com, orders@clothesbywix.com, etc.\xa0In this article, learn more about:\nSetting up additional business emails Frequently asked questions (FAQs)Note:In order to set up additional Google Workspace business emails you must first purchase additional business emails.\xa0Setting up additional business emails\nGo to Business Email in your account. Click Show User Info on the relevant account Click the More Actions icon \xa0\xa0next to the account you want to set up \xa0 Select Set Up User. Sign in to your Google Workspace account:\xa0\n    \nEnter your email address. Click Next. Enter your password.   Click Users. Click Add new user. Enter the user details and set a password (optional). Click Add.What's next?It can take up to 24 hours for Google Workspace services to be available to the new user.\xa0If the user attempts to use a service that's not yet available, they'll see a message that they don't have access to it.FAQsWe are here to help with all your questions. Click a question below to learn more:How will I be billed for any additional business emails I purchase?When purchasing an additional business email, you are billed immediately and the renewal occurs on the same date as your existing, original business email subscription.\xa0The initial charge covers the period from when you add the additional business email up to the renewal date of the original business email subscription.Can I purchase as many business emails as I want for a domain?There is a limit of 300 business emails. Additionally, there is a limit of 20 emails purchased per transaction."), Document(metadata={'id': '7a2109a7643cefe52eaad4779d868dd6fc845b8ab32bc8f131c4c63d53cb7456', 'url': 'https://support.wix.com/en/article/wix-editor-changing-your-ogimage', 'title': 'Wix Editor: Changing Your Og:Image', 'article_type': 'article'}, page_content="Wix Editor: Changing Your Og:Image\nChoose which thumbnail image to display when sharing your site on Facebook, X or other social networks. You can set a different og:image for each page of your site, or one image for the whole site.In this article, learn more about:\xa0\nChanging the og:image for a page Changing the og:image for a site Frequently asked questions (FAQs)Changing the og:image for a pageSet a unique og:image for each page or an individual page on your site. Make each page stand out from the rest and create a tailored social sharing experience.\xa0To change the og:image for an individual page:\nClick Pages & Menu \xa0 on the left Editor menu. Click the relevant page. Click More Actions . Select Social share.\xa0\xa0\nClick Upload Image. Select an image or click + Upload Media to upload a new one. Click Add to Page. Publish your site.Did you know?You can also set the page's og:title and og:description from the Social share settings.Changing the og:image for a siteYou can also set one og:image for every page on your site to reinforce your brand, and provide a consistent sharing experience.\xa0To change the og:image for your whole site:\nOpen your site's settings. Click Website settings. Scroll down to General social image and click Upload Image. Select an image or click + Upload Media to upload a new one. Click Choose File to add it. Click Save at the top of the dashboard. Publish your site.FAQsSelect a question to learn more about og:images.Do my images need to be a specific size? Og:images should have an aspect ratio of 1.91:1. This means that the width should be 1.9 X the height to avoid cropping issues. Learn more about og:image recommendations.What happens if I don’t add an og:image for a page? The site og:image is used.What image is shown when I share a blog post on Facebook?You can add cover images to your blog posts to choose how they are displayed on Facebook.")]

# Step 2: Initialize the Embedder
provider = os.getenv("EMBEDDER_PROVIDER", "cohere")
try:
    embedder = Embedder(provider=provider, model_name=os.getenv("EMBEDDER_MODEL", "embed-english-v3.0"), cache_enabled=True, user_agent="my--app/1.0")
except ImportError as e:
    print(f"Failed to initialize embedder for provider '{provider}': {e}")
    raise

# Step 3: Embed documents using FAISS with HNSW index
embedder.embed_documents(docs, index_type="hnsw")

# Step 4: Perform a similarity search using FAISS
vectorstore = embedder.get_vectorstore()
results_with_scores = vectorstore.similarity_search_with_score("I would  like to know the cost of upgrading my email plan?", k=2)
print("\n🔍 FAISS Search Results:")

for doc, score in results_with_scores:
    print(f"- {doc.page_content} | Score: {score:.4f} | Metadata: {doc.metadata}")


# Step 5: Perform a simple cosine similarity search (no FAISS)
simple_results = embedder.simple_similarity_search("I would  like to know the cost of upgrading my email plan?", docs, top_k=2)
print("\n🧮 Simple Cosine Similarity Results:")
for doc, score in simple_results:
    print(f"- {doc.page_content} | Score: {score:.4f} | Metadata: {doc.metadata}")

# Step 6: Save and load vector store
embedder.save_vectorstore("faiss_index")
embedder.load_vectorstore("faiss_index")

# Step 7: Save and load cache
embedder.save_cache("embedding_cache.pkl")
embedder.load_cache("embedding_cache.pkl")

## findindg : vwctorstore got better scores than simple cosine similarity search
