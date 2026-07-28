from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
vs=VectorStoreService(DashScopeEmbeddings(model="text-embedding-v4"))
question="奖学金申请条件是什么，奖学金具体额度是多少"
print("normal")
for d in vs.get_retriever().stream(question):
    print(d)

print("reranker")
for d in vs.get_reranker_retriever().stream(question):
    print(d)