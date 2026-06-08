{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 🧠 Enterprise RAG Knowledge Base\n",
    "## Data Science Final Project - 4th Semester\n",
    "\n",
    "**Dataset:** Enterprise RAG Challenge Dataset (Kaggle: `rrr3try/enterprise-rag-markdown`)\n",
    "\n",
    "### Pipeline Overview\n",
    "```\n",
    "Documents → Preprocess → Chunk → Embed → FAISS Store\n",
    "                                              ↓\n",
    "Query → Embed → Hybrid Retrieve → Rerank → LLM → Answer\n",
    "```"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Setup & Installation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Install dependencies\n",
    "!pip install sentence-transformers faiss-cpu rank-bm25 pypdf streamlit fastapi uvicorn -q\n",
    "print('✅ Dependencies installed')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\n",
    "sys.path.insert(0, '..')\n",
    "\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "plt.style.use('seaborn-v0_8-whitegrid')\n",
    "print('✅ Imports successful')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Download Kaggle Dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Option A: Download from Kaggle (requires API token)\n",
    "# !kaggle datasets download -d rrr3try/enterprise-rag-markdown -p ../data/raw --unzip\n",
    "\n",
    "# Option B: Use built-in sample documents (no API needed)\n",
    "from scripts.ingest_documents import create_sample_documents\n",
    "samples_dir = create_sample_documents()\n",
    "print(f'✅ Sample documents created at: {samples_dir}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Initialize the RAG Pipeline"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.pipeline.rag_pipeline import RAGPipeline\n",
    "\n",
    "# Initialize pipeline (auto-loads existing index if available)\n",
    "pipeline = RAGPipeline(auto_load=True)\n",
    "print('✅ Pipeline initialized')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Document Ingestion"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Ingest documents from the sample directory\n",
    "result = pipeline.ingest_directory('data/sample_documents')\n",
    "\n",
    "print('📊 Ingestion Results:')\n",
    "for k, v in result.items():\n",
    "    print(f'  {k:25s}: {v}')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize chunk distribution\n",
    "docs = pipeline.list_documents()\n",
    "df_docs = pd.DataFrame(docs)\n",
    "\n",
    "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n",
    "\n",
    "# Bar chart: chunks per document\n",
    "df_docs.set_index('filename')['chunk_count'].plot(\n",
    "    kind='bar', ax=axes[0], color='steelblue', edgecolor='white'\n",
    ")\n",
    "axes[0].set_title('Chunks per Document', fontsize=13, fontweight='bold')\n",
    "axes[0].set_xlabel('Document')\n",
    "axes[0].set_ylabel('Number of Chunks')\n",
    "axes[0].tick_params(axis='x', rotation=30)\n",
    "\n",
    "# Pie chart: document type distribution\n",
    "type_counts = df_docs['file_type'].value_counts()\n",
    "axes[1].pie(type_counts.values, labels=type_counts.index, autopct='%1.0f%%',\n",
    "            colors=sns.color_palette('Set2'))\n",
    "axes[1].set_title('Document Types', fontsize=13, fontweight='bold')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.savefig('data/ingestion_stats.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "print('✅ Chart saved to data/ingestion_stats.png')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Embedding Visualization"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize chunk embeddings using PCA\n",
    "from sklearn.decomposition import PCA\n",
    "from sklearn.preprocessing import LabelEncoder\n",
    "\n",
    "# Get all embeddings from vector store\n",
    "chunks = pipeline.vector_store._chunks\n",
    "embeddings = pipeline.embedder.embed_chunks(chunks)\n",
    "\n",
    "# Reduce to 2D with PCA\n",
    "pca = PCA(n_components=2, random_state=42)\n",
    "coords = pca.fit_transform(embeddings)\n",
    "\n",
    "# Get document labels\n",
    "labels = [c.metadata.get('filename', 'unknown') for c in chunks]\n",
    "le = LabelEncoder()\n",
    "label_ids = le.fit_transform(labels)\n",
    "\n",
    "# Plot\n",
    "fig, ax = plt.subplots(figsize=(10, 7))\n",
    "scatter = ax.scatter(coords[:, 0], coords[:, 1], \n",
    "                     c=label_ids, cmap='tab10', alpha=0.7, s=50, edgecolors='white')\n",
    "\n",
    "# Legend\n",
    "handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=plt.cm.tab10(i/len(le.classes_)),\n",
    "           markersize=10, label=name) for i, name in enumerate(le.classes_)]\n",
    "ax.legend(handles=handles, loc='upper right', fontsize=9)\n",
    "\n",
    "ax.set_title('Document Chunk Embeddings (PCA 2D Projection)', fontsize=14, fontweight='bold')\n",
    "ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')\n",
    "ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.savefig('data/embeddings_pca.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "\n",
    "print(f'Explained variance: {pca.explained_variance_ratio_.sum():.1%}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Query the Knowledge Base"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "def pretty_query(question, mode='hybrid', top_k=5):\n",
    "    \"\"\"Run a query and display results nicely.\"\"\"\n",
    "    result = pipeline.query(question, top_k=top_k, mode=mode)\n",
    "    \n",
    "    print('=' * 70)\n",
    "    print(f'❓ QUESTION: {question}')\n",
    "    print('=' * 70)\n",
    "    print(f'\\n💡 ANSWER:')\n",
    "    print(result['answer'])\n",
    "    print(f'\\n📊 METADATA:')\n",
    "    print(f'  Confidence:     {result[\"confidence\"]:.2%}')\n",
    "    print(f'  Response Time:  {result[\"retrieval_time_ms\"]} ms')\n",
    "    print(f'  Model:          {result[\"model\"]}')\n",
    "    \n",
    "    if result.get('sources'):\n",
    "        print(f'\\n📎 TOP SOURCES:')\n",
    "        for i, src in enumerate(result['sources'][:3]):\n",
    "            print(f'  [{i+1}] {src[\"filename\"]} | relevance={src[\"relevance_score\"]:.4f}')\n",
    "            print(f'      {src[\"preview\"][:120]}...')\n",
    "    \n",
    "    return result"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Test queries\n",
    "r1 = pretty_query('What is the return policy for customers?')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "r2 = pretty_query('What was the revenue in fiscal year 2024?')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "r3 = pretty_query('What embedding model is used and what are the dimensions?')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "r4 = pretty_query('What are the password requirements for employees?')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Retrieval Mode Comparison"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Compare dense vs sparse vs hybrid retrieval\n",
    "test_questions = [\n",
    "    'What is the data breach response protocol?',\n",
    "    'FAISS index types',\n",
    "    'Premium membership benefits',\n",
    "]\n",
    "\n",
    "modes = ['dense', 'sparse', 'hybrid']\n",
    "comparison = []\n",
    "\n",
    "for question in test_questions:\n",
    "    row = {'question': question[:40]}\n",
    "    for mode in modes:\n",
    "        r = pipeline.query(question, top_k=3, mode=mode, return_sources=True)\n",
    "        row[f'{mode}_confidence'] = r['confidence']\n",
    "        row[f'{mode}_time_ms'] = r['retrieval_time_ms']\n",
    "    comparison.append(row)\n",
    "\n",
    "df_compare = pd.DataFrame(comparison)\n",
    "print('\\n📊 Retrieval Mode Comparison (Confidence Scores):')\n",
    "display(df_compare[['question'] + [f'{m}_confidence' for m in modes]].round(3))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize mode comparison\n",
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n",
    "\n",
    "# Confidence comparison\n",
    "conf_data = df_compare[['question'] + [f'{m}_confidence' for m in modes]]\n",
    "conf_data.set_index('question')[[f'{m}_confidence' for m in modes]].plot(\n",
    "    kind='bar', ax=axes[0],\n",
    "    color=['#2196F3', '#FF9800', '#4CAF50'],\n",
    "    edgecolor='white'\n",
    ")\n",
    "axes[0].set_title('Confidence Score by Retrieval Mode', fontweight='bold')\n",
    "axes[0].set_ylabel('Confidence Score')\n",
    "axes[0].legend(['Dense', 'Sparse', 'Hybrid'])\n",
    "axes[0].tick_params(axis='x', rotation=30)\n",
    "\n",
    "# Response time comparison\n",
    "time_data = df_compare[['question'] + [f'{m}_time_ms' for m in modes]]\n",
    "time_data.set_index('question')[[f'{m}_time_ms' for m in modes]].plot(\n",
    "    kind='bar', ax=axes[1],\n",
    "    color=['#2196F3', '#FF9800', '#4CAF50'],\n",
    "    edgecolor='white'\n",
    ")\n",
    "axes[1].set_title('Response Time by Retrieval Mode (ms)', fontweight='bold')\n",
    "axes[1].set_ylabel('Time (ms)')\n",
    "axes[1].legend(['Dense', 'Sparse', 'Hybrid'])\n",
    "axes[1].tick_params(axis='x', rotation=30)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.savefig('data/mode_comparison.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Evaluation"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.evaluation.evaluator import RAGEvaluator, EvalSample\n",
    "\n",
    "# Ground truth Q&A pairs\n",
    "eval_data = [\n",
    "    {'question': 'What is the standard return window for customers?',\n",
    "     'answer': 'Customers may return products within 30 days of purchase.'},\n",
    "    {'question': 'What is the minimum password length?',\n",
    "     'answer': 'Passwords must be a minimum of 12 characters.'},\n",
    "    {'question': 'What was the total revenue in FY2024?',\n",
    "     'answer': 'Total revenue reached $847.3 million.'},\n",
    "    {'question': 'Which embedding model is used by default?',\n",
    "     'answer': 'The default model is sentence-transformers/all-MiniLM-L6-v2.'},\n",
    "    {'question': 'How quickly must a data breach be reported?',\n",
    "     'answer': 'Within 2 hours of discovery to the CISO.'},\n",
    "]\n",
    "\n",
    "evaluator = RAGEvaluator(use_semantic_similarity=False)\n",
    "samples = []\n",
    "\n",
    "for item in eval_data:\n",
    "    result = pipeline.query(item['question'])\n",
    "    contexts = [s['preview'] for s in result.get('sources', [])]\n",
    "    samples.append(EvalSample(\n",
    "        question=item['question'],\n",
    "        ground_truth_answer=item['answer'],\n",
    "        generated_answer=result.get('answer', ''),\n",
    "        retrieved_contexts=contexts,\n",
    "    ))\n",
    "\n",
    "eval_results = evaluator.evaluate_dataset(samples)\n",
    "print('✅ Evaluation complete!')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize evaluation results\n",
    "metrics = {\n",
    "    'Context\\nPrecision': eval_results['context_precision'],\n",
    "    'Context\\nRecall': eval_results['context_recall'],\n",
    "    'Answer\\nFaithfulness': eval_results['answer_faithfulness'],\n",
    "    'Answer\\nRelevancy': eval_results['answer_relevancy'],\n",
    "    'Overall\\nScore': eval_results['overall_score'],\n",
    "}\n",
    "\n",
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))\n",
    "\n",
    "# Bar chart\n",
    "colors = ['#4CAF50' if v > 0.7 else '#FF9800' if v > 0.5 else '#F44336'\n",
    "          for v in metrics.values()]\n",
    "bars = ax1.bar(metrics.keys(), metrics.values(), color=colors, edgecolor='white', linewidth=1.5)\n",
    "ax1.set_ylim(0, 1.1)\n",
    "ax1.set_ylabel('Score (0-1)', fontsize=12)\n",
    "ax1.set_title('RAG Pipeline Evaluation Metrics', fontsize=13, fontweight='bold')\n",
    "ax1.axhline(y=0.7, color='gray', linestyle='--', alpha=0.5, label='Good threshold (0.7)')\n",
    "ax1.legend()\n",
    "for bar, val in zip(bars, metrics.values()):\n",
    "    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,\n",
    "             f'{val:.3f}', ha='center', va='bottom', fontweight='bold')\n",
    "\n",
    "# Radar chart\n",
    "radar_metrics = list(metrics.keys())[:4]  # Exclude overall\n",
    "values = [metrics[m] for m in radar_metrics]\n",
    "N = len(radar_metrics)\n",
    "angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()\n",
    "values += values[:1]\n",
    "angles += angles[:1]\n",
    "\n",
    "ax2 = plt.subplot(122, polar=True)\n",
    "ax2.plot(angles, values, 'o-', linewidth=2, color='#2196F3')\n",
    "ax2.fill(angles, values, alpha=0.25, color='#2196F3')\n",
    "ax2.set_xticks(angles[:-1])\n",
    "ax2.set_xticklabels([m.replace('\\n', ' ') for m in radar_metrics], fontsize=10)\n",
    "ax2.set_ylim(0, 1)\n",
    "ax2.set_yticks([0.25, 0.5, 0.75, 1.0])\n",
    "ax2.set_title('Radar Plot', fontsize=13, fontweight='bold', pad=20)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.savefig('data/evaluation_results.png', dpi=150, bbox_inches='tight')\n",
    "plt.show()\n",
    "print('✅ Evaluation charts saved!')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 9. Pipeline Statistics Summary"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "stats = pipeline.get_stats()\n",
    "\n",
    "print('═' * 50)\n",
    "print('   ENTERPRISE RAG - FINAL PIPELINE SUMMARY')\n",
    "print('═' * 50)\n",
    "print(f\"  Status:           {stats['pipeline_status'].upper()}\")\n",
    "print(f\"  Total Chunks:     {stats['vector_store']['total_chunks']}\")\n",
    "print(f\"  Unique Docs:      {stats['vector_store']['unique_documents']}\")\n",
    "print(f\"  Embedding Model:  {stats['embedding_model']}\")\n",
    "print(f\"  LLM Model:        {stats['llm_model']}\")\n",
    "print(f\"  Retrieval Mode:   {stats['retrieval_mode']}\")\n",
    "print(f\"  Reranker:         {stats['reranker']}\")\n",
    "print(f\"  Chunk Size:       {stats['config']['chunk_size']} tokens\")\n",
    "print(f\"  Chunk Overlap:    {stats['config']['chunk_overlap']} tokens\")\n",
    "print(f\"  Top-K Retrieval:  {stats['config']['top_k']}\")\n",
    "print('═' * 50)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.9.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
