### Imports

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import zipfile
import rarfile
import psutil
import time
import math
import json
import os

from capymoa.classifier import (AdaptiveRandomForestClassifier)

from capymoa.evaluation import prequential_evaluation

from capymoa.drift.detectors import ADWIN

from capymoa.stream import NumpyStream
from capymoa.stream import Schema

from IPython.utils import process
from datetime import datetime
from collections import Counter, deque
from scipy.io import arff
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (hamming_loss, f1_score)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import MiniBatchKMeans
from sklearn.naive_bayes import GaussianNB

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

"""### Datasets"""

PROJECT_DIR = Path("/disk2/iara/projetos/active_learning_multilabel")

DATASET_DIR = PROJECT_DIR / "datasets"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
LOGS_DIR = PROJECT_DIR / "logs"

dataset_paths = {
    "flags": DATASET_DIR / "flags" / "flags.arff",
    "chd-49": DATASET_DIR / "chd-49.arff",
    "emotions": DATASET_DIR / "emotions" / "emotions.arff",
    "scene": DATASET_DIR / "scene" / "scene.arff",
    "birds": DATASET_DIR / "birds" / "birds.arff",
    "yeast": DATASET_DIR / "Yeast.arff",
    "water-quality": DATASET_DIR / "water-quality.arff",
    "yelp": DATASET_DIR / "yelp.arff",
    #"SynHPGrad": DATASET_DIR / "SynHPGrad.arff",
    #"SynHPInc": DATASET_DIR / "SynHPInc.arff",
}

n_labels_dict = {
    "flags": 7,
    "chd-49": 6,
    "emotions": 6,
    "scene": 6,
    "birds": 19,
    "yeast": 14,
    "water-quality": 14,
    "yelp": 5,  
    #"SynHPGrad": 8,
    #"SynHPInc": 8
}

def load_multilabel_dataset(dataset_name):

    #carregamento específico para ARFF esparso
    if dataset_name == ".":
        return load_sparse_arff(dataset_name)

    dataset_path = dataset_paths[dataset_name]

    n_labels = n_labels_dict[dataset_name]

    # carregar arff
    data, meta = arff.loadarff(dataset_path)

    # dataframe
    df = pd.DataFrame(data)

    # converter bytes -> string/int
    for col in df.columns:

        if df[col].dtype == object:

            df[col] = df[col].apply(
                lambda x: x.decode('utf-8')
                if isinstance(x, bytes)
                else x
            )

    # converter tudo para float
    df = df.astype(float)

    # dataset com labels no começo
    if dataset_name in ["SynHPGrad", "SynHPInc", "yeast"]:

        Y = df.iloc[:, :n_labels].values.astype(int)
        X = df.iloc[:, n_labels:].values

    # datasets com labels no final
    else:

        X = df.iloc[:, :-n_labels].values
        Y = df.iloc[:, -n_labels:].values.astype(int)

        # adaptação p/ water-quality: valores > 0 indicam presença da label
        if dataset_name == "water-quality":
            Y = (Y > 0).astype(int)

    return X, Y

def load_sparse_arff(dataset_name):
    path = dataset_paths[dataset_name]

    attributes = []
    rows = []
    reading_data = False

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("%"):
                continue

            if line.lower().startswith("@attribute"):
                attributes.append(line)

            elif line.lower().startswith("@data"):
                reading_data = True

            elif reading_data:
                # Inicializa todos os atributos com zero
                row = np.zeros(len(attributes), dtype=float)

                # Remove as chaves externas
                content = line.strip("{}")

                # Preenche os valores explicitamente armazenados
                for item in content.split(","):
                    index, value = item.strip().split(maxsplit=1)
                    row[int(index)] = float(value)

                rows.append(row)

    data = np.asarray(rows)

    n_labels = n_labels_dict[dataset_name]

    X = data[:, :-n_labels]
    Y = data[:, -n_labels:].astype(int)

    return X, Y


def run_elbow_experiment(
    dataset_name,
    k_values=range(2, 21),
    random_state=42,
    batch_size=100
):
    """
    Executa o Elbow Method para escolher o número de clusters (K).

    O experimento utiliza exatamente o mesmo split usado no
    run_experiment():
        - 30% para treinamento inicial
        - 70% para o stream
        - shuffle=False

    O clustering é feito apenas sobre X_train.
    """
    print()
    print(f"ELBOW METHOD | Dataset: {dataset_name}")


    # Carregar dataset
    X, Y = load_multilabel_dataset(dataset_name)

    # Mesmo split do run_experiment()
    X_train, X_stream, Y_train, Y_stream = train_test_split(
        X,
        Y,
        test_size=0.70,
        shuffle=False
    )

    print(
        f"Train: {len(X_train)} | "
        f"Stream: {len(X_stream)}"
    )

    # Testar diferentes valores de K
    results = []

    for k in k_values:

        # Não permite q K seja maior que o número de instâncias disponíveis no treino
        if k > len(X_train):
            print(
                f"K={k} ignorado: "
                f"maior que o número de instâncias de treino."
            )
            continue

        model = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            batch_size=min(batch_size, len(X_train)),
            n_init=10
        )

        model.fit(X_train)

        inertia = model.inertia_

        results.append({
            "Dataset": dataset_name,
            "K": k,
            "Inertia": inertia
        })

        print(
            f"K={k:2d} | "
            f"Inertia={inertia:.4f}"
        )

    # Transformar resultados em DataFrame
    results_df = pd.DataFrame(results)

    # Criar diretório para resultados do Elbow
    elbow_dir = RESULTS_DIR / "elbow"
    elbow_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Salvar resultados numéricos
    csv_path = elbow_dir / f"{dataset_name}_elbow.csv"

    results_df.to_csv(
        csv_path,
        index=False
    )

    print(f"\nResultados salvos em:")
    print(csv_path)

    # Cria o  gráfico
    plt.figure(figsize=(8, 5))

    plt.plot(
        results_df["K"],
        results_df["Inertia"],
        marker="o"
    )

    plt.xlabel("Número de clusters (K)")
    plt.ylabel("Inércia (WCSS)")
    plt.title(
        f"Elbow Method - MiniBatchKMeans - {dataset_name}"
    )

    plt.xticks(results_df["K"])
    plt.grid(True)
    plt.tight_layout()

    # Salva o gráfico
    figure_path = elbow_dir / f"{dataset_name}_elbow.png"

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Gráfico salvo em:")
    print(figure_path)

    return results_df


"""### Métricas de avaliação"""

# métricas
metrics = {
    "f1_macro": "Macro-F1",
    "f1_micro": "Micro-F1",
    "hamming": "Hamming Loss",
    "exact_match": "Exact Match"
}

"""### Adaptive Threshold"""
class AdaptiveThreshold:

    def __init__(self, block_size, budget):

        self.block_size = block_size
        self.percentile = (1 - budget) * 100

        self.threshold = None

    def initialize(self, scores):

        self.threshold = np.percentile(
            scores,
            self.percentile
        )

        print(
            f"[AdaptiveThreshold] Inicialização | "
            f"n_scores={len(scores)} | "
            f"percentile={self.percentile:.1f} | "
            f"min={np.min(scores):.4f} | "
            f"max={np.max(scores):.4f} | "
            f"threshold={self.threshold:.4f}"
        )

    def update_block(self, scores):
        
        if len(scores) > 0:
            self.threshold = np.percentile(
                scores,
                self.percentile
            )

            print(
                f"[AdaptiveThreshold] Atualização | "
                f"n_scores={len(scores)} | "
                f"percentile={self.percentile:.1f} | "
                f"min={np.min(scores):.4f} | "
                f"max={np.max(scores):.4f} | "
                f"threshold={self.threshold:.4f}"
            )

    def get_threshold(self):

        return self.threshold


def sample_randomization_factor(sigma, rng):

    if sigma is None or sigma == 0:
        return 1.0

    eta = rng.normal(
        loc=1.0,
        scale=sigma
    )

    eta = max(eta, 1e-6)

    return float(eta)

class RandomizationDiagnostics:

    def __init__(self):

        self.total_evaluated = 0

        self.unchanged_query = 0
        self.unchanged_rejection = 0

        self.promoted_queries = 0
        self.prevented_queries = 0

    def update(self, original_decision, randomized_decision):

        self.total_evaluated += 1

        if original_decision and randomized_decision:

            self.unchanged_query += 1

        elif not original_decision and not randomized_decision:

            self.unchanged_rejection += 1

        elif not original_decision and randomized_decision:

            self.promoted_queries += 1

        else:

            self.prevented_queries += 1

    def get_results(self):

        changed = (
            self.promoted_queries +
            self.prevented_queries
        )

        return {
            "Randomization_Evaluated": self.total_evaluated,

            "Randomization_Unchanged_Query":
                self.unchanged_query,

            "Randomization_Unchanged_Rejection":
                self.unchanged_rejection,

            "Randomization_Promoted":
                self.promoted_queries,

            "Randomization_Prevented":
                self.prevented_queries,

            "Randomization_Changed":
                changed,

            "Randomization_Change_Rate":
                changed / max(1, self.total_evaluated)
        }
    
    def update_pool(
        self,
        original_selected,
        randomized_selected,
        pool_size
    ):

        original_selected = set(original_selected)
        randomized_selected = set(randomized_selected)

        for idx in range(pool_size):

            self.update(
                original_decision=idx in original_selected,
                randomized_decision=idx in randomized_selected
            )

"""### Binary Relevance"""

class BinaryRelevance:

    def __init__(self, model_class, n_labels, schema, model_params=None):

        self.n_labels = n_labels
        self.models = []

        if model_params is None:
            model_params = {}

        for _ in range(n_labels):

            model = model_class(
                schema=schema,
                **model_params
            )

            self.models.append(model)
        
        # >>> DIAGNÓSTICO
        self.proba_stats = {"none": 0, "len1": 0, "len2": 0}
        # <<<

    # previsão
    def predict(self, x):

        predictions = []

        temp_stream = NumpyStream(
             X=np.array([x]),
             y=np.array([0])
          )

        instance = temp_stream.next_instance()

        for model in self.models:

            pred = model.predict(instance)

            if pred is None:
                pred = 0

            predictions.append(int(pred))

        return np.array(predictions)

    # probabilidades
    def predict_proba(self, x):

        probabilities = []

        temp_stream = NumpyStream(
            X=np.array([x]),
            y=np.array([0])
        )

        instance = temp_stream.next_instance()

        for model in self.models:

            proba = model.predict_proba(instance)

            # >>> DIAGNÓSTICO
            if proba is None:
                self.proba_stats["none"] += 1
            elif len(np.ravel(proba)) == 1:
                self.proba_stats["len1"] += 1
            else:
                self.proba_stats["len2"] += 1
            # <<<

            if proba is None:
                proba = np.array([0.5, 0.5])

            probabilities.append(proba)

        return probabilities

    # treino
    def train(self, x, y, label_mask=None):

        # se não tem máscara, assume que todos os rótulos estão disponíveis
        if label_mask is None:
            label_mask = [True] * self.n_labels

        if len(label_mask) != self.n_labels:
            raise ValueError("label_mask deve ter tamanho n_labels")

        for j, model in enumerate(self.models):

            # treina apenas os rótulos observados
            if label_mask[j]:

              temp_stream = NumpyStream(
                  X=np.array([x]),
                  y=np.array([y[j]])
              )

              instance = temp_stream.next_instance()

              model.train(instance)

"""### Active Learning"""

class ActiveLearningStrategy:

    def __init__(self):

        self.total_seen = 0
        self.total_queried = 0

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):
        raise NotImplementedError

"""#### Random"""

class RandomSampling(ActiveLearningStrategy):

    def __init__(self, budget):

        super().__init__()

        self.budget = budget

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):

        self.total_seen += 1

        # orçamento esgotado
        if self.total_queried >= self.budget_limit:
            return False

        if np.random.rand() < self.budget:

            self.total_queried += 1

            return True

        return False

"""#### Uncertainty sampling"""

def compute_uncertainty(probabilities):
    uncertainties = []

    for proba in probabilities:
        # Least Confidence
        confidence = np.max(proba)
        uncertainty = 1 - confidence
        uncertainties.append(uncertainty)

    #result = np.mean(uncertainties)
    result = np.max(uncertainties)

    return result

class UncertaintySampling(ActiveLearningStrategy):

    def __init__(self, adaptive_threshold, budget):

        super().__init__()

        self.adaptive_threshold = adaptive_threshold
        self.budget = budget

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):

        self.total_seen += 1

        # orçamento esgotado
        if self.total_queried >= self.budget_limit:
            return False

        #print(probabilities)
        uncertainty = compute_uncertainty(probabilities)

        threshold = self.adaptive_threshold.get_threshold()
        '''
        print(
            f"Seen={self.total_seen} | "
            f"Threshold={threshold:.4f} | "
            f"Uncertainty={uncertainty:.4f}"
        )
        '''       
        if uncertainty >= threshold:
            self.total_queried += 1
        
            return True

        return False

"""#### Query-by-committee"""

committee_configs = [
    {
        "model_class": AdaptiveRandomForestClassifier,
        "model_params": {"random_seed": 1}
    },
    {
        "model_class": AdaptiveRandomForestClassifier,
        "model_params": {"random_seed": 2}
    },
    {
        "model_class": AdaptiveRandomForestClassifier,
        "model_params": {"random_seed": 3}
    }
]

class Committee:

    def __init__(self, committee_configs, n_labels, schema):

        self.models = []

        for config in committee_configs:

            br_model = BinaryRelevance(
                model_class=config["model_class"],
                n_labels=n_labels,
                schema=schema,
                model_params=config.get("model_params", {})
            )

            self.models.append(br_model)

    def predict_all(self, x):

        predictions = []

        for model in self.models:

            predictions.append(
                model.predict(x)
            )

        return np.array(predictions)

    def predict_proba_all(self, x):

        probabilities = []

        for model in self.models:

            probabilities.append(
                model.predict_proba(x)
            )

        return probabilities

    def train(self, x, y, label_mask=None):

        for model in self.models:

            model.train(x, y, label_mask=label_mask)

def compute_vote_entropy(predictions):

    entropies = []

    n_members = predictions.shape[0]

    for label in range(predictions.shape[1]):

        votes = predictions[:, label]

        counts = np.bincount(
            votes,
            minlength=2
        )

        probs = counts / n_members

        probs = probs[probs > 0]

        entropy = -np.sum(
            probs * np.log2(probs)
        )

        entropies.append(entropy)

    return np.mean(entropies)

class QueryByCommittee(ActiveLearningStrategy):

    def __init__(self, adaptive_threshold, budget, warmup):

        super().__init__()

        self.adaptive_threshold = adaptive_threshold
        self.budget = budget
        self.warmup = warmup

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):

        self.total_seen += 1

        # orçamento esgotado
        if self.total_queried >= self.budget_limit:
            return False

        # warm-up
        if self.total_seen <= self.warmup:

            self.total_queried += 1
            return True

        if committee_predictions is None:
            return False

        disagreement = compute_vote_entropy(committee_predictions)

        #print(f"Seen={self.total_seen} | "f"Disagreement={disagreement:.4f}")

        threshold = self.adaptive_threshold.get_threshold()
        '''
        print(
            f"Seen={self.total_seen} | "
            f"Threshold={threshold:.10f} | "
            f"Disagreement={disagreement:.10f} | "
            f"Query={disagreement >= threshold}"
        )
        '''
        if disagreement >= threshold:
            self.total_queried += 1

            return True

        return False

"""#### Cluster-Hardness Sampling (CHS)"""

def compute_jkdn(x, y, X_history, Y_history, k=5):
    """
    Calcula o Jaccard k-Disagreeing Neighbors (JkDN)
    de uma instância.

    JkDN(x_i) =
        (1/k) * soma [1 - Jaccard(Y_i, Y_j)]

    onde:
        Jaccard(Y_i, Y_j) =
            |Y_i ∩ Y_j| / |Y_i ∪ Y_j|

    Os vizinhos são obtidos a partir de X_history.
    """

    X_history = np.asarray(X_history)
    Y_history = np.asarray(Y_history)
    y = np.asarray(y)

    # Não há histórico suficiente
    if len(X_history) == 0:
        return None

    # Número de vizinhos efetivamente utilizados
    k_actual = min(k, len(X_history))

    # Encontrar os k vizinhos mais próximos
    nn = NearestNeighbors(n_neighbors=k_actual)

    nn.fit(X_history)

    _, indices = nn.kneighbors(np.asarray(x).reshape(1, -1))

    neighbor_indices = indices[0]

    # Labels dos vizinhos
    Y_neighbors = Y_history[neighbor_indices]

    # Calcula a distância de Jaccard para cada vizinho
    jaccard_distances = []

    for y_neighbor in Y_neighbors:

        intersection = np.sum(np.logical_and(y == 1, y_neighbor == 1))

        union = np.sum(np.logical_or(y == 1, y_neighbor == 1))

        # Caso os dois labelsets sejam vazios
        if union == 0:
            jaccard_distance = 0.0

        else:
            jaccard_similarity = intersection / union
            jaccard_distance = (1 - jaccard_similarity)

        jaccard_distances.append(jaccard_distance)

    # Média das distâncias de Jaccard
    jkdn = np.mean(jaccard_distances)

    return jkdn

def compute_cls(y, label_counts, n_instances):

    """
    Calcula o Critical Label Scarcity (CLS) de uma instância.

    CLS(x_i) =
        max_{y_j in Y_i} [-log P(y_j)] / log(N)

    onde:
        P(y_j) = count(y_j) / N

    As estatísticas representam somente as instâncias
    conhecidas antes da instância atual.
    """

    y = np.asarray(y)

    if n_instances <= 1:
        return None

    # Identifica as labels positivas da instância
    positive_labels = np.where(y == 1)[0]

    # Se não houver labels positivas, a dificuldade é zero
    if len(positive_labels) == 0:
        return 0.0
    
    # Frequências históricas das labels positivas
    counts = np.asarray(label_counts)[positive_labels]
    
    # Label positiva inédita: dificuldade máxima
    if np.any(counts == 0):
        return 1.0

    probabilities = counts / n_instances

    cls_values = (
        -np.log(probabilities) / np.log(n_instances)
    )

    return float(np.max(cls_values))

def compute_lss(y, labelset_counts, n_instances):

    if n_instances <= 1:
        return None

    y = np.asarray(y)

    # Identifica o labelset da instância
    key = tuple(np.where(y == 1)[0])

    # Frequência histórica do labelset
    count = labelset_counts.get(key, 0)

    # Labelset inédito: dificuldade máxima
    if count == 0:
        return 1.0

    # Probabilidade empírica
    p = count / n_instances

    # Calcula LSS
    lss = -np.log(p) / np.log(n_instances)

    return float(lss)

def compute_lci(y, Y_history):

    y = np.asarray(y)
    Y_history = np.asarray(Y_history)

    # Identifica as labels positivas da instância
    positive_labels = np.where(y == 1)[0]

    # LCI não possui pares para menos de duas labels
    if len(positive_labels) < 2:
        return 0.0

    # Não há histórico suficiente
    if len(Y_history) == 0:
        return None

    lci_values = []

    # Avalia todos os pares ordenados de labels
    for a in positive_labels:

        for b in positive_labels:

            if a == b:
                continue

            # Número de instâncias que possuem a label b
            count_b = np.sum(Y_history[:, b] == 1)

            # Número de instâncias que possuem ambas as labels
            count_ab = np.sum(
                (Y_history[:, a] == 1) &
                (Y_history[:, b] == 1)
            )

            # Probabilidade condicional P(ya | yb)
            if count_b == 0:
                p_conditional = 0.0

            else:
                p_conditional = count_ab / count_b

            # Inconsistência do par
            lci_values.append(1 - p_conditional)

    # Média das inconsistências
    lci = np.mean(lci_values)

    return float(lci)

def compute_ldd(y, Y_history):

    y = np.asarray(y)
    Y_history = np.asarray(Y_history)

    # Número total de labels
    n_labels = len(y)

    if n_labels == 0:
        return None

    # Não há histórico suficiente
    if len(Y_history) == 0:
        return None

    # Densidade de labels da instância atual
    instance_density = np.sum(y == 1) / n_labels

    # Densidade de labels das instâncias históricas
    history_densities = np.mean(Y_history, axis=1)

    # Densidade média do histórico
    mean_density = np.mean(history_densities)

    # Calcula LDD
    ldd = (instance_density - mean_density + 1) / 2

    return float(ldd)

#####################################################################
def compute_kdn(x, y, X_history, Y_history, k=5):
    """
    Calcula o kDN de uma instância para cada label.

    Cada label é tratado separadamente como um problema binário.

    kDN_j(x) =
        (1/k) * soma I(y_rj != y_j)

    onde os vizinhos são obtidos a partir de X_history.
    """

    X_history = np.asarray(X_history)
    Y_history = np.asarray(Y_history)
    y = np.asarray(y)

    # Não há histórico suficiente
    if len(X_history) == 0:
        return None

    # Número de vizinhos efetivamente utilizados
    k_actual = min(k, len(X_history))

    # Encontrar os k vizinhos mais próximos
    nn = NearestNeighbors(
        n_neighbors=k_actual
    )

    nn.fit(X_history)

    _, indices = nn.kneighbors(
        np.asarray(x).reshape(1, -1)
    )

    neighbor_indices = indices[0]

    # Labels dos vizinhos
    Y_neighbors = Y_history[neighbor_indices]

    # Discordância para cada label
    disagreements = (
        Y_neighbors != y
    )

    # Média das discordâncias entre os k vizinhos
    kdn_values = np.mean(
        disagreements,
        axis=0
    )

    return kdn_values

def compute_cb(y, class_counts, n_instances):
    """
    Calcula o Class Balance (CB) para cada label binária.

    CB(x) = P(t(x)) - 1 / |Y|

    No caso per-label, cada label é tratada como um problema
    binário, portanto |Y| = 2.

    Parameters
    ----------
    y : array-like
        Vetor de labels da instância atual (0 ou 1).
    class_counts : ndarray
        Contagem das classes 0 e 1 para cada label.
        Shape: (n_labels, 2).
    n_instances : int
        Número de instâncias utilizadas nas estatísticas.

    Returns
    -------
    cb_values : ndarray or None
        Valor de CB para cada label.
    """

    """
    Calcula o Class Balance (CB) para cada label binária.

    CB_j(x) = 1 - P(y_j) !!!

    onde P(y_j) representa a frequência histórica
    da classe observada para o label j.

    A medida utiliza o complemento da proporção da classe,
    de modo que valores maiores indiquem maior dificuldade.

    Cada label é tratado separadamente como um problema
    binário.
    """
    y = np.asarray(y)

    class_counts = np.asarray(class_counts)

    if n_instances <= 1:
        return None

    cb_values = np.zeros(len(y), dtype=float)

    for label, observed_class in enumerate(y):
        observed_class = int(observed_class)

        count = class_counts[label, observed_class]
        probability = count / n_instances

        #cb_values[label] = probability - 0.5
        cb_values[label] = 1 - probability
        '''
        print(
            f"CB | label={label} | class={observed_class} | "
            f"p={probability:.4f} | CB={cb_values[label]:.4f}"
        )
        '''
    return cb_values

def compute_mv(y, class_counts, n_instances):
    """
    Calcula a Minority Value (MV) para cada label binária.

    MV_j(x) = 1 - count(y_j) / max(count(0), count(1))

    Para manter a orientação das medidas de hardness,
    retornamos 1 - MV.

    Assim, valores maiores indicam classes mais raras.

    Parameters
    ----------
    y : array-like
        Vetor de labels da instância atual (0 ou 1).
    class_counts : ndarray
        Contagem das classes 0 e 1 para cada label.
        Shape: (n_labels, 2).
    n_instances : int
        Número de instâncias utilizadas nas estatísticas.

    Returns
    -------
    ndarray or None
        Vetor de dificuldade por label, entre 0 e 1.
    """

    y = np.asarray(y)
    class_counts = np.asarray(class_counts)

    if n_instances <= 0:
        return None

    mv_values = np.full(len(y), np.nan, dtype=float)

    for label, observed_class in enumerate(y):

        observed_class = int(observed_class)

        if observed_class not in (0, 1):
            raise ValueError("As labels devem ser binárias (0 ou 1).")

        majority_count = np.max(class_counts[label])

        # Não há informação suficiente para essa label
        if majority_count <= 0:
            continue

        observed_count = class_counts[label, observed_class]

        # MV original
        mv = observed_count / majority_count

        # Inversão para que valores maiores indiquem dificuldade
        mv_values[label] = 1.0 - mv

    return mv_values
#####################################################################

def compute_global_hardness(
    x,
    y,
    X_history,
    Y_history,
    label_counts,
    n_instances,
    labelset_counts,
    k=5
):

    jkdn = compute_jkdn(
        x, y,
        X_history,
        Y_history,
        k=k
    )

    cls = compute_cls(
        y=y,
        label_counts=label_counts,
        n_instances=n_instances
    )

    lss = compute_lss(
        y=y,
        labelset_counts=labelset_counts,
        n_instances=n_instances
    )

    lci = compute_lci(
        y,
        Y_history
    )

    ldd = compute_ldd(
        y,
        Y_history
    )

    return {
        "JkDN": jkdn,
        "CLS": cls,
        "LSS": lss,
        "LCI": lci,
        "LDD": ldd
    }


def compute_offline_global_hardness(X, Y, k=5):
    """Calcula as cinco medidas offline em esquema leave-one-out."""

    X = np.asarray(X)
    Y = np.asarray(Y)
    n_instances, n_labels = Y.shape

    if n_instances < 3:
        raise ValueError(
            "São necessárias pelo menos 3 instâncias no treino "
            "para calcular as cinco medidas leave-one-out."
        )

    measures = ["JkDN", "CLS", "LSS", "LCI", "LDD"]
    hardness = np.zeros((n_instances, len(measures)), dtype=float)

    # Estatísticas calculadas uma única vez; removemos a instância i em cada linha.
    total_label_counts = np.sum(Y, axis=0)
    total_densities = np.mean(Y, axis=1)
    total_density_sum = np.sum(total_densities)
    total_labelset_counts = Counter(
        tuple(np.where(row == 1)[0]) for row in Y
    )

    # Contagens conjuntas para o LCI.
    cooccurrence = Y.T @ Y

    # Busca os vizinhos uma única vez, excluindo a própria instância.
    k_actual = min(k, n_instances - 1)
    nn = NearestNeighbors(n_neighbors=min(k_actual + 1, n_instances))
    nn.fit(X)
    neighbor_indices = nn.kneighbors(X, return_distance=False)

    for i in range(n_instances):
        y = Y[i]
        n_history = n_instances - 1

        # JkDN: vizinhos mais próximos, sem a própria instância.
        neighbors = [idx for idx in neighbor_indices[i] if idx != i][:k_actual]
        if len(neighbors) == 0:
            raise ValueError("Não foi possível obter vizinhos leave-one-out.")

        distances = []
        for idx in neighbors:
            y_neighbor = Y[idx]
            intersection = np.sum((y == 1) & (y_neighbor == 1))
            union = np.sum((y == 1) | (y_neighbor == 1))
            distances.append(0.0 if union == 0 else 1 - intersection / union)
        hardness[i, 0] = np.mean(distances)

        # CLS: frequência das labels positivas nas demais instâncias.
        positive_labels = np.where(y == 1)[0]
        counts = total_label_counts[positive_labels] - 1
        if len(positive_labels) == 0:
            cls = 0.0
        elif np.any(counts == 0):
            cls = 1.0
        else:
            probabilities = counts / n_history
            cls = float(np.max(-np.log(probabilities) / np.log(n_history)))
        hardness[i, 1] = cls

        # LSS: frequência do labelset nas demais instâncias.
        key = tuple(positive_labels)
        count = total_labelset_counts[key] - 1
        lss = 1.0 if count == 0 else -np.log(count / n_history) / np.log(n_history)
        hardness[i, 2] = float(lss)

        # LCI: média das inconsistências entre pares ordenados de labels.
        if len(positive_labels) < 2:
            lci = 0.0
        else:
            lci_values = []
            for a in positive_labels:
                for b in positive_labels:
                    if a == b:
                        continue
                    count_b = total_label_counts[b] - int(y[b])
                    count_ab = cooccurrence[a, b] - int(y[a] * y[b])
                    p_conditional = 0.0 if count_b == 0 else count_ab / count_b
                    lci_values.append(1 - p_conditional)
            lci = float(np.mean(lci_values))
        hardness[i, 3] = lci

        # LDD: densidade comparada à média das demais instâncias.
        instance_density = np.mean(y)
        mean_density = (total_density_sum - total_densities[i]) / n_history
        hardness[i, 4] = (instance_density - mean_density + 1) / 2

    return hardness

class ClusterManager:

    def __init__(
        self,
        n_clusters,
        random_state=42,
        batch_size=100,
        mode="global",
        n_labels=None,
        clustering_data="hardness"
    ):

        if mode not in ["global", "per_label"]:
            raise ValueError("mode deve ser 'global' ou 'per_label'.")

        if clustering_data not in ["X", "hardness", "combined"]:
            raise ValueError(
                "clustering_data deve ser 'X', 'hardness' ou 'combined'."
            )

        self.n_clusters = n_clusters
        self.random_state = random_state
        self.batch_size = batch_size
        self.mode = mode
        self.n_labels = n_labels
        self.clustering_data = clustering_data

        self.model = None
        self.models_per_label = None

        # Centróides dinâmicos no espaço de X
        self.x_centroids = None
        self.x_centroid_counts = None

    def fit(self, X, hardness=None):

        n_clusters = min(self.n_clusters, len(X))
        batch_size = min(self.batch_size, len(X))

        # GLOBAL
        if self.mode == "global":

            if self.clustering_data == "X":

                clustering_data = X

            elif self.clustering_data == "hardness":

                if hardness is None:
                    raise ValueError("Hardness deve ser informado.")

                clustering_data = hardness

            else:

                if hardness is None:
                    raise ValueError("Hardness deve ser informado.")

                clustering_data = np.hstack([X, hardness])

            self.model = MiniBatchKMeans(
                n_clusters=n_clusters,
                random_state=self.random_state,
                batch_size=batch_size,
                n_init=10
            )

            self.model.fit(clustering_data)

            # Quando o clustering não é feito diretamente em X,
            # representamos os clusters por centróides no espaço de X.
            if self.clustering_data != "X":

                labels = self.model.labels_

                self.x_centroids = []
                self.x_centroid_counts = []

                for cluster_id in range(n_clusters):

                    cluster_mask = labels == cluster_id

                    if np.any(cluster_mask):

                        centroid = np.mean(
                            np.asarray(X)[cluster_mask],
                            axis=0
                        )

                        count = np.sum(cluster_mask)

                    else:

                        nearest = np.argmin(
                            np.linalg.norm(
                                np.asarray(clustering_data)
                                - self.model.cluster_centers_[cluster_id],
                                axis=1
                            )
                        )

                        centroid = np.asarray(X)[nearest]
                        count = 1

                    self.x_centroids.append(centroid)
                    self.x_centroid_counts.append(count)

                self.x_centroids = np.asarray(self.x_centroids)
                self.x_centroid_counts = np.asarray(
                    self.x_centroid_counts
                )

        # PER_LABEL
        else:

            self.models_per_label = []

            for label in range(self.n_labels):

                model = MiniBatchKMeans(
                    n_clusters=n_clusters,
                    random_state=self.random_state + label,
                    batch_size=batch_size,
                    n_init=10
                )

                model.fit(X)

                self.models_per_label.append(model)

    def get_cluster(self, x):

        x = np.asarray(x).reshape(1, -1)

        # GLOBAL
        if self.mode == "global":

            if self.x_centroids is not None:

                distances = np.linalg.norm(
                    self.x_centroids - x,
                    axis=1
                )

                return int(np.argmin(distances))

            return int(self.model.predict(x)[0])

        # PER_LABEL
        else:

            return [
                int(model.predict(x)[0])
                for model in self.models_per_label
            ]

    def update(self, x, cluster_id=None):

        x = np.asarray(x).reshape(1, -1)

        # GLOBAL
        if self.mode == "global":

            # Clustering diretamente em X
            if self.clustering_data == "X":

                self.model.partial_fit(x)

            # Clustering em hardness ou X + hardness
            else:

                if cluster_id is None:
                    cluster_id = self.get_cluster(x)

                count = self.x_centroid_counts[cluster_id]

                self.x_centroids[cluster_id] += (
                    x[0] - self.x_centroids[cluster_id]
                ) / (count + 1)

                self.x_centroid_counts[cluster_id] += 1

        # PER_LABEL
        else:

            for model in self.models_per_label:
                model.partial_fit(x)

    @property

    def n_clusters_actual(self):

        # GLOBAL:
        if self.mode == "global":
            if self.model is None:
                return 0

            return self.model.n_clusters
        
        # PER_LABEL:
        else:
            if self.models_per_label is None:
                return 0
            
            return [model.n_clusters for model in self.models_per_label]

def append_labeled_instance(strategy, x, y):
    """
    Insere uma instância já consultada na janela de histórico.

    Se a fila estiver cheia, remove primeiro a instância mais antiga e
    desfaz sua contribuição nas estatísticas. Assim, todas as medidas
    usam exatamente a mesma janela de instâncias rotuladas.
    """
    x = np.asarray(x).copy()
    y = np.asarray(y).copy()

    if len(strategy.X_history) == strategy.X_history.maxlen:
        old_y = strategy.Y_history.popleft()
        strategy.X_history.popleft()

        strategy.label_counts -= old_y
        strategy.n_instances -= 1

        old_labelset = tuple(np.where(old_y == 1)[0])
        strategy.labelset_counts[old_labelset] -= 1
        if strategy.labelset_counts[old_labelset] <= 0:
            del strategy.labelset_counts[old_labelset]

        for label, observed_class in enumerate(old_y):
            strategy.class_counts[label, int(observed_class)] -= 1

        strategy.cb_n_instances -= 1

    strategy.X_history.append(x)
    strategy.Y_history.append(y)

    strategy.label_counts += y
    strategy.n_instances += 1

    labelset = tuple(np.where(y == 1)[0])
    strategy.labelset_counts[labelset] += 1

    for label, observed_class in enumerate(y):
        strategy.class_counts[label, int(observed_class)] += 1

    strategy.cb_n_instances += 1

def record_global_hardness_observation(strategy, x):

    cluster_id = strategy.cluster_manager.get_cluster(x)

    for measure in strategy.hardness_block_values:

        value = strategy.get_hardness(
            cluster_id,
            measure=measure
        )

        if value is not None and np.isfinite(value):
            strategy.hardness_block_values[measure].append(float(value))


def update_global_hardness_thresholds(strategy):

    for measure, values in strategy.hardness_block_values.items():

        if len(values) > 0:

            strategy.hardness_adaptive_thresholds[measure].update_block(
                values
            )

            strategy.hardness_thresholds[measure] = (
                strategy.hardness_adaptive_thresholds[measure].get_threshold()
            )

    n_clusters = strategy.cluster_manager.n_clusters_actual

    n_hard = sum(
        strategy.is_hard_cluster(c)
        for c in range(n_clusters)
    )

    print(f"Clusters difíceis: {n_hard}/{n_clusters}")

    # Prepara a coleta do próximo bloco.
    for values in strategy.hardness_block_values.values():
        values.clear()

class ClusterHardness(ActiveLearningStrategy):

    def __init__(
        self,
        adaptive_threshold,
        budget,
        cluster_manager,
        alpha=0.5,
        randomization_sigma=None
    ):

        super().__init__()

        self.adaptive_threshold = adaptive_threshold
        self.budget = budget
        self.cluster_manager = cluster_manager
        self.alpha = alpha
        self.randomization_sigma = randomization_sigma
        self.k = 5
        self.X_history = deque()
        self.Y_history = deque()

        # Frequência histórica de cada labelset (usada pelo LSS)
        self.labelset_counts = Counter()

        # Estatísticas agregadas usadas pelo CLS global
        self.label_counts = None
        self.n_instances = 0

        # Estatísticas usadas pelo CB per-label
        self.class_counts = None
        self.cb_n_instances = 0
        
        '''
        GLOBAL:
        hardness[measure][cluster_id] = H_c

        PER_LABEL:
        hardness[measure][label][cluster_id] = H_{j,c}
        '''

        self.hardness = {}

        # número de observações usadas para cada cluster
        self.cluster_counts = {}

        # Usado no modo global
        self.last_cluster_id = None

        # Usado no modo per_label
        self.last_cluster_ids = None

        # Score usado na última decisão
        self.last_score = None
        self.hardness_thresholds = {}
        self.hardness_block_values = {measure: [] for measure in ["JkDN", "CLS", "LSS", "LCI", "LDD"]}

    def get_hardness_values(self, cluster_id):

        measures = ["JkDN", "CLS", "LSS", "LCI", "LDD"]
        return {
            measure: self.get_hardness(cluster_id, measure=measure)
            for measure in measures
        }

    def is_hard_cluster(self, cluster_id, threshold_scale=1.0):

        measures = ["JkDN", "CLS", "LSS", "LCI", "LDD"]

        values = {
            measure: self.get_hardness(cluster_id, measure=measure)
            for measure in measures
        }

        return sum(
            values[measure] is not None
            and np.isfinite(values[measure])
            and measure in self.hardness_thresholds
            and values[measure] > (
                self.hardness_thresholds[measure] * threshold_scale
            )
            for measure in measures
        ) >= 3

    def initialize_hardness(
        self,
        x,
        difficulty,
        measure
    ):

        cluster_info = self.cluster_manager.get_cluster(x)

        # GLOBAL: difficulty é escalar
        if self.cluster_manager.mode == "global":
            
            cluster_id = cluster_info
            self.update_hardness(cluster_id, difficulty, measure=measure)

        # PER_LABEL: difficulty é um vetor
        else:
            cluster_ids = cluster_info

            for label, cluster_id in enumerate(cluster_info):

                value = difficulty[label]

                if value is not None and np.isfinite(value):
                    self.update_hardness(
                        cluster_id,
                        value,
                        label=label,
                        measure=measure
                    )

    
    def update_hardness(
        self,
        cluster_id,
        difficulty,
        label=None,
        measure=None
    ):

        if measure is None:
            raise ValueError("É necessário informar a medida de hardness.")

        # GLOBAL
        if self.cluster_manager.mode == "global":

            if measure not in self.hardness:
                self.hardness[measure] = {}
                self.cluster_counts[measure] = {}

            if cluster_id not in self.hardness[measure]:

                self.hardness[measure][cluster_id] = difficulty
                self.cluster_counts[measure][cluster_id] = 1

            else:

                old_hardness = self.hardness[measure][cluster_id]

                self.hardness[measure][cluster_id] = (
                    self.alpha * old_hardness
                    + (1 - self.alpha) * difficulty
                )

                self.cluster_counts[measure][cluster_id] += 1

        # PER_LABEL
        else:

            if measure not in self.hardness:
                self.hardness[measure] = {}
                self.cluster_counts[measure] = {}

            if label not in self.hardness[measure]:
                self.hardness[measure][label] = {}
                self.cluster_counts[measure][label] = {}

            if cluster_id not in self.hardness[measure][label]:

                self.hardness[measure][label][cluster_id] = difficulty
                self.cluster_counts[measure][label][cluster_id] = 1

            else:

                old_hardness = self.hardness[measure][label][cluster_id]

                self.hardness[measure][label][cluster_id] = (
                    self.alpha * old_hardness
                    + (1 - self.alpha) * difficulty
                )

                self.cluster_counts[measure][label][cluster_id] += 1
    
    def update_cls_statistics(self, y_true):
        """
        Atualiza as estatísticas agregadas usadas pelo CLS.

        A atualização ocorre somente depois que o labelset
        verdadeiro da instância já foi obtido.
        """

        y_true = np.asarray(y_true)

        if self.label_counts is None:
            self.label_counts = np.zeros(len(y_true), dtype=int)

        self.label_counts += y_true
        self.n_instances += 1

    def update_cb_statistics(self, y_true):
        y_true = np.asarray(y_true)

        if self.class_counts is None:
            self.class_counts = np.zeros(
                (len(y_true), 2),
                dtype=int
            )

        for label, observed_class in enumerate(y_true):
            self.class_counts[label, int(observed_class)] += 1

        self.cb_n_instances += 1
    
    
    def update_lss_statistics(self, y_true):

        labelset = tuple(np.where(np.asarray(y_true) == 1)[0])

        self.labelset_counts[labelset] += 1

    def get_hardness(
        self,
        cluster_id,
        label=None,
        measure=None
    ):
        # GLOBAL:
        if self.cluster_manager.mode == "global":

            # cluster ainda não observado
            if measure not in self.hardness:
                return None

            return self.hardness[measure].get(cluster_id)

        
        # PER_LABEL:
        else:
            # label ainda não observado
            if measure not in self.hardness:
                return None

            # cluster ainda não observado
            if label not in self.hardness[measure]:
                return None

            return self.hardness[measure][label].get(cluster_id)

    def get_score(self, cluster_info):

        # GLOBAL: média de JkDN, CLS e LSS disponíveis
        if self.cluster_manager.mode == "global":

            measures = ["JkDN", "CLS", "LSS", "LCI", "LDD"]

            hardness_values = []

            for measure in measures:

                value = self.get_hardness(
                    cluster_info,
                    measure=measure
                )

                if value is not None and np.isfinite(value):
                    hardness_values.append(value)

            if len(hardness_values) == 0:
                return 0.0

            return float(np.mean(hardness_values))

        # PER_LABEL: média de kDN, CB e MV por label; depois, média entre os labels.
        else:

            measures = ["kDN", "CB", "MV"]

            label_scores = []

            for label, cluster_id in enumerate(cluster_info):

                hardness_values = []

                for measure in measures:

                    value = self.get_hardness(
                        cluster_id,
                        measure=measure,
                        label=label
                    )

                    if value is not None and np.isfinite(value):
                        hardness_values.append(value)

                if len(hardness_values) > 0:
                    label_scores.append(np.mean(hardness_values))

            if len(label_scores) == 0:
                return 0.0

            return float(np.mean(label_scores))

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):

        self.total_seen += 1

        self.last_score = None

        # orçamento esgotado
        if self.total_queried >= self.budget_limit:
            return False

        # identifica o cluster antes de atualizar o clustering
        cluster_info = self.cluster_manager.get_cluster(x)

        # calcula o score de acordo com o modo
        score = self.get_score(cluster_info)

        # salva o score usado na decisão
        self.last_score = score

        # GLOBAL:
        if self.cluster_manager.mode == "global":

            # guarda o cluster usado na decisão
            self.last_cluster_id = cluster_info
    
        # PER_LABEL:
        else:

            # guarda os clusters usados na decisão
            self.last_cluster_ids = cluster_info
            
        self.cluster_manager.update(x)

        # Sorteia um único fator para esta instância
        eta = sample_randomization_factor(
            self.randomization_sigma,
            self.randomization_rng
        )

        if self.cluster_manager.mode == "global":
            ###
            original_decision = self.is_hard_cluster(
                cluster_info,
                threshold_scale=1.0
            )

            randomized_decision = self.is_hard_cluster(
                cluster_info,
                threshold_scale=eta
            )
            ###
            '''
            queried = self.is_hard_cluster(
                cluster_info,
                threshold_scale=eta
            )
            '''

        else:

            threshold = self.adaptive_threshold.get_threshold()
            ###
            original_decision = score >= threshold
            ###
            randomized_threshold = threshold * eta
            randomized_decision = score >= randomized_threshold
            #queried = score >= randomized_threshold
        
        # Registra o efeito da randomização
        self.randomization_diagnostics.update(
            original_decision,
            randomized_decision
        )

        # Executa somente a decisão randomizada
        if randomized_decision:

            self.total_queried += 1

            return True

        return False

        '''
        if queried:

            self.total_queried += 1

            return True

        return False
        '''

    def update_after_query(
        self,
        x,
        y_true,
    ):

        # GLOBAL: medidas de dificuldade multi-label
        if self.cluster_manager.mode == "global":

            cluster_id = self.last_cluster_id

            # Calcula as medidas de dificuldade para a instância rotulada:
            hardness = compute_global_hardness(
                x=x,
                y=y_true,
                X_history=self.X_history,
                Y_history=self.Y_history,
                label_counts=self.label_counts,
                n_instances=self.n_instances,
                labelset_counts=self.labelset_counts,
                k=self.k
            )

            # Armazena as medidas válidas no cluster correspondente
            for measure, value in hardness.items():

                if value is not None and np.isfinite(value):

                    self.update_hardness(
                        cluster_id,
                        value,
                        measure=measure
                    )

        # PER_LABEL: medidas de dificuldade single-label
        else:

            cluster_ids = self.last_cluster_ids

            # Calcula as medidas de dificuldade para a instância rotulada:
            kdn = compute_kdn(
                x, y_true, self.X_history, self.Y_history, k=self.k
            )

            cb_values = compute_cb(
                y=y_true,
                class_counts=self.class_counts,
                n_instances=self.cb_n_instances
            )

            mv = compute_mv(
                y_true,
                class_counts=self.class_counts,
                n_instances=self.cb_n_instances
            )

            # Associa cada medida ao cluster de cada label
            for label, cluster_id in enumerate(cluster_ids):

                hardness = {
                    "kDN": kdn[label] if kdn is not None else None,
                    "CB": cb_values[label] if cb_values is not None else None,
                    "MV": mv[label] if mv is not None else None
                }

                for measure, value in hardness.items():

                    if value is not None and np.isfinite(value):
                        self.update_hardness(
                            cluster_id,
                            value,
                            label=label,
                            measure=measure
                        )

        # Atualiza o histórico (fila) somente depois dos cálculos
        append_labeled_instance(self, x, y_true)

"""#### Cluster-Hardness + Uncertainty Sampling"""

class ClusterHardnessUncertainty(ClusterHardness):

    def __init__(
        self,
        adaptive_threshold,
        budget,
        cluster_manager,
        alpha=0.5,
        uncertainty_weight=0.5,
        randomization_sigma=None
    ):

        super().__init__(
            adaptive_threshold,
            budget,
            cluster_manager,
            alpha,
            randomization_sigma=randomization_sigma
        )

        self.uncertainty_weight = uncertainty_weight

        self.last_hardness = None
        self.last_uncertainty = None
        self.last_score = None
    
    def compute_score(self, hardness, uncertainty):

        return (
            (1 - self.uncertainty_weight) * hardness
            + self.uncertainty_weight * uncertainty
        )

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):
    
        self.total_seen += 1

        self.last_hardness = None
        self.last_uncertainty = None
        self.last_score = None

        # orçamento esgotado
        if self.total_queried >= self.budget_limit:
            return False

        # identifica o cluster antes de atualizar o clustering
        cluster_info = self.cluster_manager.get_cluster(x)

        # calcula o score de acordo com o modo
        hardness = self.get_score(cluster_info)

        # calcula a incerteza da instância
        uncertainty = compute_uncertainty(probabilities)

        # combina os scores
        score = self.compute_score(hardness, uncertainty)

        # salva os scores usados na decisão
        self.last_hardness = hardness
        self.last_uncertainty = uncertainty
        self.last_score = score

        # GLOBAL:
        if self.cluster_manager.mode == "global":
            
            # guarda o cluster usado na decisão
            self.last_cluster_id = cluster_info

        # PER_LABEL:
        else:
            
            # guarda os clusters usados na decisão
            self.last_cluster_ids = cluster_info

        # atualiza o clustering usando somente X
        self.cluster_manager.update(x)

        # Randomização da decisão de consulta
        eta = sample_randomization_factor(
            self.randomization_sigma,
            self.randomization_rng
        )

        threshold = self.adaptive_threshold.get_threshold()
        original_decision = score >= threshold
        randomized_decision = score >= threshold * eta

        if self.cluster_manager.mode == "global":

            original_decision = (
                original_decision
                and self.is_hard_cluster(
                    cluster_info,
                    threshold_scale=1.0
                )
            )

            randomized_decision = (
                randomized_decision
                and self.is_hard_cluster(
                    cluster_info,
                    threshold_scale=eta
                )
            )

        # Diagnóstico
        self.randomization_diagnostics.update(
            original_decision,
            randomized_decision
        )

        # Decisão efetiva
        if randomized_decision:

            self.total_queried += 1

            return True

        return False
        '''
        # GLOBAL: verifica se o cluster é difícil utilizando os thresholds randomizados.
        # threshold atual da combinação hardness + incerteza + randomization
        if (
            self.cluster_manager.mode == "global"
            and not self.is_hard_cluster(
                cluster_info,
                threshold_scale=eta
            )
        ):
            return False

        # Randomiza temporariamente o threshold híbrido
        threshold = self.adaptive_threshold.get_threshold()

        randomized_threshold = threshold * eta
        
        if score >= randomized_threshold:

            self.total_queried += 1

            return True

        return False
        '''

"""#### Cluster-Hardness + Query-by-Committee"""
class ClusterHardnessQueryByCommittee(ClusterHardness):

    def __init__(
        self,
        adaptive_threshold,
        budget,
        cluster_manager,
        alpha=0.5,
        qbc_weight=0.5,
        randomization_sigma=None
    ):

        super().__init__(
            adaptive_threshold,
            budget,
            cluster_manager,
            alpha,
            randomization_sigma=randomization_sigma
        )

        self.qbc_weight = qbc_weight
        self.max_vote_entropy = (
            -(2/3) * np.log2(2/3)
            -(1/3) * np.log2(1/3)
        )

        self.last_hardness = None
        self.last_disagreement = None
        self.last_score = None
    
    def normalize_qbc(self, disagreement):
        """
        Normaliza o vote entropy para o intervalo [0, 1].
        Para 3 classificadores binários, o máximo é H(2/3, 1/3).
        """
        return disagreement / self.max_vote_entropy


    def normalize_hardness(self, hardness):

        if self.cluster_manager.mode == "global":
            return hardness

        return hardness

    def compute_score(self, hardness, disagreement):

        qbc_norm = self.normalize_qbc(disagreement)
        hard_norm = self.normalize_hardness(hardness)

        return (
            self.qbc_weight * qbc_norm
            + (1 - self.qbc_weight) * hard_norm
        )
    
    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):

        self.total_seen += 1

        self.last_hardness = None
        self.last_uncertainty = None
        self.last_score = None

        # orçamento esgotado
        if self.total_queried >= self.budget_limit:
            return False

        # identifica o cluster antes de atualizar o clustering
        cluster_info = self.cluster_manager.get_cluster(x)

        # calcula o score de acordo com o modo
        hardness = self.get_score(cluster_info)

        # calcula a discordância do comitê
        disagreement = compute_vote_entropy(committee_predictions)

        # combina os scores
        score = self.compute_score(hardness, disagreement)

        # salva os scores usados na decisão
        self.last_hardness = hardness
        self.last_disagreement = disagreement
        self.last_score = score

        # GLOBAL:
        if self.cluster_manager.mode == "global":
            
            # guarda o cluster usado na decisão
            self.last_cluster_id = cluster_info
            '''
            print(
                f"Seen={self.total_seen} | "
                f"Cluster={cluster_info} | "
                f"MeanHardness={hardness:.10f} | "
                f"Disagreement={disagreement:.10f} | "
                f"Score={score:.10f} | "
                f"Threshold={self.adaptive_threshold.get_threshold():.10f}"
            )
            '''
        # PER_LABEL:
        else:
            
            # guarda os clusters usados na decisão
            self.last_cluster_ids = cluster_info

        # atualiza o clustering usando somente X
        self.cluster_manager.update(x)

        # Randomização da decisão de consulta
        eta = sample_randomization_factor(
            self.randomization_sigma,
            self.randomization_rng
        )

        threshold = self.adaptive_threshold.get_threshold()
        original_decision = score >= threshold
        randomized_decision = score >= threshold * eta

        if self.cluster_manager.mode == "global":

            original_decision = (
                original_decision
                and self.is_hard_cluster(
                    cluster_info,
                    threshold_scale=1.0
                )
            )

            randomized_decision = (
                randomized_decision
                and self.is_hard_cluster(
                    cluster_info,
                    threshold_scale=eta
                )
            )

        # Diagnóstico
        self.randomization_diagnostics.update(
            original_decision,
            randomized_decision
        )

        # Decisão efetiva
        if randomized_decision:

            self.total_queried += 1

            return True

        return False
        '''
        # GLOBAL: verifica se o cluster é difícil
        # utilizando os thresholds randomizados
        if (
            self.cluster_manager.mode == "global"
            and not self.is_hard_cluster(
                cluster_info,
                threshold_scale=eta
            )
        ):
            return False

        # Randomiza temporariamente o threshold híbrido
        threshold = self.adaptive_threshold.get_threshold()

        randomized_threshold = threshold * eta

        if score >= randomized_threshold:

            self.total_queried += 1

            return True

        return False
        '''
"""#### Bounds"""

"""##### Lower Bound -> sem consultas (budget = 0%)"""
class NoQuery(ActiveLearningStrategy):

    def __init__(self):

        super().__init__()

        self.budget = 0

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):

        self.total_seen += 1

        return False

"""##### Upper Bound -> aprendizado totalmente supervisionado (budget = 100%)"""
class FullSupervision(ActiveLearningStrategy):

    def __init__(self):

        super().__init__()

        self.budget = 1.0

    def query(
        self,
        x=None,
        y_true=None,
        y_pred=None,
        probabilities=None,
        committee_predictions=None,
        committee_probabilities=None
    ):

        self.total_seen += 1
        self.total_queried += 1

        return True

"""### Pool-based Active Learning"""
class Pool:

    def __init__(self, pool_size):

        self.pool_size = pool_size
        self.instances = []

    def add(
        self,
        x,
        y,
        y_pred,
        probabilities,
        committee_predictions=None,
        committee_probabilities=None,
        stream_index=None
    ):

        self.instances.append({
            "x": x,
            "y": y,
            "y_pred": y_pred,
            "probabilities": probabilities,
            "committee_predictions": committee_predictions,
            "committee_probabilities": committee_probabilities,
            "stream_index": stream_index
        })

    def is_full(self):

        return len(self.instances) >= self.pool_size

    def clear(self):

        self.instances = []

    def __len__(self):

        return len(self.instances)

class PoolBasedStrategy(ActiveLearningStrategy):

    def __init__(self, budget):

        super().__init__()

        self.budget = budget

    def query_pool(self, pool):

        raise NotImplementedError

"""#### Random"""
class PoolRandomSampling(PoolBasedStrategy):

    def __init__(self, budget):

        super().__init__(budget)

    def query_pool(self, pool):

        self.total_seen += len(pool.instances)

        remaining_budget = self.budget_limit - self.total_queried

        if remaining_budget <= 0:
            return []

        k = min(
            self.pool_budget,
            remaining_budget,
            len(pool.instances)
        )

        indices = np.random.choice(
            len(pool.instances),
            size=k,
            replace=False
        )

        self.total_queried += len(indices)

        return indices

"""#### Uncertainty sampling"""
class PoolUncertaintySampling(PoolBasedStrategy):

    def __init__(self, budget):

        super().__init__(budget)

    def query_pool(self, pool):

        self.total_seen += len(pool.instances)

        remaining_budget = self.budget_limit - self.total_queried

        if remaining_budget <= 0:
            return []

        scores = []

        for inst in pool.instances:

            u = compute_uncertainty(
                inst["probabilities"]
            )

            scores.append(u)

        order = np.argsort(scores)[::-1]

        k = min(
            self.pool_budget,
            remaining_budget,
            len(order)
        )

        selected = order[:k]

        self.total_queried += len(selected)

        return selected

"""#### Query-by-committee"""
class PoolQueryByCommittee(PoolBasedStrategy):

    def __init__(self, budget):

        super().__init__(budget)

    def query_pool(self, pool):

        self.total_seen += len(pool.instances)

        remaining_budget = (
            self.budget_limit - self.total_queried
        )

        if remaining_budget <= 0:
            return []

        scores = []

        for inst in pool.instances:

            disagreement = compute_vote_entropy(
                inst["committee_predictions"]
            )

            scores.append(disagreement)

        # ordenar da maior discordância para a menor
        order = np.argsort(scores)[::-1]

        k = min(
            self.pool_budget,
            remaining_budget,
            len(order)
        )

        selected = order[:k]

        self.total_queried += len(selected)

        return selected

"""### Pool Cluster-Hardness Sampling (CHS)"""
class PoolClusterHardness(PoolBasedStrategy):

    def __init__(
        self,
        budget,
        cluster_manager,
        hardness,
        alpha=0.5,
        randomization_sigma=None
    ):
        super().__init__(budget)

        self.cluster_manager = cluster_manager
        self.hardness = hardness
        self.k = 5
        self.alpha = alpha
        self.randomization_sigma = randomization_sigma
        self.X_history = deque()
        self.Y_history = deque()
        self.labelset_counts = Counter()
        self.cluster_counts = {}

        # Estatísticas usadas pelo CLS global
        self.label_counts = None
        self.n_instances = 0

        # Estatísticas usadas pelo CB per-label
        self.class_counts = None
        self.cb_n_instances = 0
        self.hardness_thresholds = {}
        self.hardness_block_values = {m: [] for m in ["JkDN", "CLS", "LSS", "LCI", "LDD"]}
    
    def is_hard_cluster(self, cluster_id, threshold_scale=1.0):

        measures = ["JkDN", "CLS", "LSS", "LCI", "LDD"]

        values = {
            measure: self.get_hardness(
                cluster_id,
                measure=measure
            )
            for measure in measures
        }

        return sum(
            values[measure] is not None
            and np.isfinite(values[measure])
            and measure in self.hardness_thresholds
            and values[measure] > (
                self.hardness_thresholds[measure] * threshold_scale
            )
            for measure in measures
        ) >= 3

    def update_hardness(
        self,
        cluster_id,
        difficulty,
        label=None,
        measure=None
    ):

        if measure is None:
            raise ValueError("É necessário informar a medida de hardness.")

        # GLOBAL
        if self.cluster_manager.mode == "global":

            if measure not in self.hardness:
                self.hardness[measure] = {}
                self.cluster_counts[measure] = {}

            if cluster_id not in self.hardness[measure]:

                self.hardness[measure][cluster_id] = difficulty
                self.cluster_counts[measure][cluster_id] = 1

            else:

                old_hardness = self.hardness[measure][cluster_id]

                self.hardness[measure][cluster_id] = (
                    self.alpha * old_hardness
                    + (1 - self.alpha) * difficulty
                )

                self.cluster_counts[measure][cluster_id] += 1

        # PER_LABEL
        else:

            if measure not in self.hardness:
                self.hardness[measure] = {}
                self.cluster_counts[measure] = {}

            if label not in self.hardness[measure]:
                self.hardness[measure][label] = {}
                self.cluster_counts[measure][label] = {}

            if cluster_id not in self.hardness[measure][label]:

                self.hardness[measure][label][cluster_id] = difficulty
                self.cluster_counts[measure][label][cluster_id] = 1

            else:

                old_hardness = self.hardness[measure][label][cluster_id]

                self.hardness[measure][label][cluster_id] = (
                    self.alpha * old_hardness
                    + (1 - self.alpha) * difficulty
                )

                self.cluster_counts[measure][label][cluster_id] += 1


    def initialize_hardness(self, x, difficulty, measure):

        cluster_info = self.cluster_manager.get_cluster(x)

        # GLOBAL
        if self.cluster_manager.mode == "global":

            if difficulty is not None and np.isfinite(difficulty):

                self.update_hardness(
                    cluster_info,
                    difficulty,
                    measure=measure
                )

        # PER_LABEL
        else:

            for label, cluster_id in enumerate(cluster_info):

                value = difficulty[label]

                if value is not None and np.isfinite(value):

                    self.update_hardness(
                        cluster_id,
                        value,
                        label=label,
                        measure=measure
                    )
    
    def get_hardness(self, cluster_id, measure, label=None):

        # GLOBAL
        if self.cluster_manager.mode == "global":

            if measure not in self.hardness:
                return None

            return self.hardness[measure].get(cluster_id)

        # PER_LABEL
        else:

            if measure not in self.hardness:
                return None

            if label not in self.hardness[measure]:
                return None

            return self.hardness[measure][label].get(cluster_id)


    def get_score(self, x):

        cluster_info = self.cluster_manager.get_cluster(x)

        # GLOBAL
        if self.cluster_manager.mode == "global":

            measures = ["JkDN", "CLS", "LSS", "LCI", "LDD"]

            hardness_values = []

            for measure in measures:

                value = self.get_hardness(
                    cluster_info,
                    measure=measure
                )

                if value is not None and np.isfinite(value):
                    hardness_values.append(value)

            if len(hardness_values) == 0:
                return 0.0

            return float(np.mean(hardness_values))

        # PER_LABEL
        else:

            measures = ["kDN", "CB", "MV"]

            label_scores = []

            for label, cluster_id in enumerate(cluster_info):

                hardness_values = []

                for measure in measures:

                    value = self.get_hardness(
                        cluster_id,
                        measure=measure,
                        label=label
                    )

                    if value is not None and np.isfinite(value):
                        hardness_values.append(value)

                if len(hardness_values) > 0:
                    label_scores.append(np.mean(hardness_values))

            if len(label_scores) == 0:
                return 0.0

            return float(np.mean(label_scores))

    def update_after_query(self, x, y_true):

        # GLOBAL: medidas de dificuldade multi-label
        if self.cluster_manager.mode == "global":

            # Identifica o cluster da instância
            cluster_id = self.cluster_manager.get_cluster(x)

            # Calcula as cinco métricas usando apenas o histórico anterior
            hardness = compute_global_hardness(
                x=x,
                y=y_true,
                X_history=self.X_history,
                Y_history=self.Y_history,
                label_counts=self.label_counts,
                n_instances=self.n_instances,
                labelset_counts=self.labelset_counts,
                k=self.k
            )

            # Armazena as medidas válidas
            for measure, value in hardness.items():

                if value is not None and np.isfinite(value):

                    self.update_hardness(
                        cluster_id,
                        value,
                        measure=measure
                    )

        # PER_LABEL: medidas single-label
        else:

            cluster_ids = self.cluster_manager.get_cluster(x)

            kdn = compute_kdn(
                x, y_true,
                self.X_history, self.Y_history,
                k=self.k
            )

            cb_values = compute_cb(
                y=y_true,
                class_counts=self.class_counts,
                n_instances=self.cb_n_instances
            )

            mv = compute_mv(
                y_true,
                class_counts=self.class_counts,
                n_instances=self.cb_n_instances
            )

            for label, cluster_id in enumerate(cluster_ids):

                hardness = {
                    "kDN": kdn[label] if kdn is not None else None,
                    "CB": cb_values[label] if cb_values is not None else None,
                    "MV": mv[label] if mv is not None else None
                }

                for measure, value in hardness.items():

                    if value is not None and np.isfinite(value):

                        self.update_hardness(
                            cluster_id,
                            value,
                            label=label,
                            measure=measure
                        )

        # Atualiza o histórico (fila) somente depois dos cálculos
        append_labeled_instance(self, x, y_true)


    def update_cls_statistics(self, y_true):

        for label, value in enumerate(y_true):
            if value == 1:
                self.label_counts[label] += 1

        self.n_instances += 1

    def update_cb_statistics(self, y_true):

        for label, value in enumerate(y_true):
            self.class_counts[label, int(value)] += 1

        self.cb_n_instances += 1

    def update_lss_statistics(self, y_true):

        labelset = tuple(np.where(np.asarray(y_true) == 1)[0])

        self.labelset_counts[labelset] += 1

    ###
    def select_from_scores(self, scores, remaining_budget):

        order = np.argsort(scores)[::-1]

        eligible = [
            idx for idx in order
            if np.isfinite(scores[idx])
        ]

        k = min(
            self.pool_budget,
            remaining_budget,
            len(eligible)
        )

        return eligible[:k]
    ###

    def query_pool(self, pool):

        self.total_seen += len(pool.instances)

        remaining_budget = (
            self.budget_limit - self.total_queried
        )

        if remaining_budget <= 0:
            return []

        original_scores = []
        randomized_scores = []

        for inst in pool.instances:

            eta = sample_randomization_factor(
                self.randomization_sigma,
                self.randomization_rng
            )

            score = self.get_score(inst["x"])

            if self.cluster_manager.mode == "global":

                cluster_id = self.cluster_manager.get_cluster(
                    inst["x"]
                )

                original_eligible = self.is_hard_cluster(
                    cluster_id,
                    threshold_scale=1.0
                )

                randomized_eligible = self.is_hard_cluster(
                    cluster_id,
                    threshold_scale=eta
                )

            else:

                original_eligible = True
                randomized_eligible = True

            original_scores.append(
                score if original_eligible else -np.inf
            )

            randomized_scores.append(
                score / eta if randomized_eligible else -np.inf
            )

        # Seleção sem randomização
        original_selected = self.select_from_scores(
            original_scores,
            remaining_budget
        )

        # Seleção com randomização
        selected = self.select_from_scores(
            randomized_scores,
            remaining_budget
        )

        # Diagnósticos
        self.randomization_diagnostics.update_pool(
            original_selected=original_selected,
            randomized_selected=selected,
            pool_size=len(pool.instances)
        )

        # Atualiza o orçamento somente com as consultas efetivas
        self.total_queried += len(selected)

        return selected

"""#### Pool Cluster-Hardness + Uncertainty Sampling"""
class PoolClusterHardnessUncertainty(PoolClusterHardness):

    def __init__(
        self,
        budget,
        cluster_manager,
        hardness,
        alpha=0.5,
        uncertainty_weight=0.5,
        randomization_sigma=None
    ):

        super().__init__(
            budget=budget,
            cluster_manager=cluster_manager,
            hardness=hardness,
            alpha=alpha,
            randomization_sigma=randomization_sigma
        )

        self.uncertainty_weight = uncertainty_weight

    def query_pool(self, pool):

        self.total_seen += len(pool.instances)

        remaining_budget = (
            self.budget_limit - self.total_queried
        )

        if remaining_budget <= 0:
            return []

        original_scores = []
        randomized_scores = []

        for inst in pool.instances:

            eta = sample_randomization_factor(
                self.randomization_sigma,
                self.randomization_rng
            )

            # Hardness do CHS
            hardness = self.get_score(inst["x"])

            # Uncertainty Sampling
            uncertainty_score = compute_uncertainty(
                inst["probabilities"]
            )

            # Score combinado
            score = (
                (1 - self.uncertainty_weight) * hardness
                + self.uncertainty_weight * uncertainty_score
            )

            if self.cluster_manager.mode == "global":

                cluster_id = self.cluster_manager.get_cluster(
                    inst["x"]
                )

                original_eligible = self.is_hard_cluster(
                    cluster_id,
                    threshold_scale=1.0
                )

                randomized_eligible = self.is_hard_cluster(
                    cluster_id,
                    threshold_scale=eta
                )

            else:

                original_eligible = True
                randomized_eligible = True

            original_scores.append(
                score if original_eligible else -np.inf
            )

            randomized_scores.append(
                score / eta if randomized_eligible else -np.inf
            )

        # Seleção sem randomização
        original_selected = self.select_from_scores(
            original_scores,
            remaining_budget
        )

        # Seleção com randomização
        selected = self.select_from_scores(
            randomized_scores,
            remaining_budget
        )

        # Diagnósticos
        self.randomization_diagnostics.update_pool(
            original_selected=original_selected,
            randomized_selected=selected,
            pool_size=len(pool.instances)
        )

        self.total_queried += len(selected)

        return selected

"""#### Pool Cluster-Hardness + Query-by-Committee"""
class PoolClusterHardnessQueryByCommittee(PoolClusterHardness):
    
    def __init__(
        self,
        budget,
        cluster_manager,
        hardness,
        alpha=0.5,
        qbc_weight=0.5,
        randomization_sigma=None
    ):

        super().__init__(
            budget=budget,
            cluster_manager=cluster_manager,
            hardness=hardness,
            alpha=alpha,
            randomization_sigma=randomization_sigma
        )

        self.qbc_weight = qbc_weight
        # Máximo do vote entropy para 3 classificadores binários
        self.max_vote_entropy = (
            -(2/3) * np.log2(2/3)
            -(1/3) * np.log2(1/3)
        )

        self.last_hardness = None
        self.last_disagreement = None
        self.last_score = None
    
    def normalize_qbc(self, disagreement):
        """
        Normaliza o vote entropy para [0, 1].
        """

        return disagreement / self.max_vote_entropy

    def normalize_hardness(self, hardness):

        if self.cluster_manager.mode == "global":
            return hardness

        return hardness
    
    def compute_score(self, hardness, disagreement):

        qbc_norm = self.normalize_qbc(disagreement)
        hard_norm = self.normalize_hardness(hardness)

        return (
            self.qbc_weight * qbc_norm
            + (1 - self.qbc_weight) * hard_norm
        )

    def query_pool(self, pool):

        self.total_seen += len(pool.instances)

        remaining_budget = (
            self.budget_limit - self.total_queried
        )

        if remaining_budget <= 0:
            return []

        original_scores = []
        randomized_scores = []

        for inst in pool.instances:

            eta = sample_randomization_factor(
                self.randomization_sigma,
                self.randomization_rng
            )

            # Cluster-Hardness
            hardness = self.get_score(inst["x"])

            # QBC
            disagreement = compute_vote_entropy(
                inst["committee_predictions"]
            )

            # Score combinado
            score = self.compute_score(
                hardness,
                disagreement
            )

            if self.cluster_manager.mode == "global":

                cluster_id = self.cluster_manager.get_cluster(
                    inst["x"]
                )

                original_eligible = self.is_hard_cluster(
                    cluster_id,
                    threshold_scale=1.0
                )

                randomized_eligible = self.is_hard_cluster(
                    cluster_id,
                    threshold_scale=eta
                )

            else:

                original_eligible = True
                randomized_eligible = True

            original_scores.append(
                score if original_eligible else -np.inf
            )

            randomized_scores.append(
                score / eta if randomized_eligible else -np.inf
            )

        # Seleção sem randomização
        original_selected = self.select_from_scores(
            original_scores,
            remaining_budget
        )

        # Seleção com randomização
        selected = self.select_from_scores(
            randomized_scores,
            remaining_budget
        )

        # Diagnósticos
        self.randomization_diagnostics.update_pool(
            original_selected=original_selected,
            randomized_selected=selected,
            pool_size=len(pool.instances)
        )

        self.total_queried += len(selected)

        return selected

"""### Cálculo de budget por pool"""
def compute_pool_budget(strategy, n_instances, pool_size):

    strategy.budget_limit = int(strategy.budget * n_instances)

    n_pools = math.ceil(n_instances / pool_size)

    strategy.pool_budget = max(1, math.ceil(strategy.budget_limit / n_pools))

    print(f"Budget total: {strategy.budget_limit}")
    print(f"Number of pools: {n_pools}")
    print(f"Budget per pool: {strategy.pool_budget}")

"""### Salvar resultados"""

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

RESULTS_DIR = Path(
    f"/disk2/iara/projetos/active_learning_multilabel/results/run_{RUN_TIMESTAMP}"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_result(
    dataset,
    strategy,
    budget=None,
    mode="online",
    results=None,
    output_dir=RESULTS_DIR
):

    # Salva um experimento em um CSV.
    # Se o arquivo já existir, adiciona uma nova linha.

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{mode}_results.csv"

    row = {
        "Dataset": dataset,
        "Strategy": strategy,
        "Budget": budget,
        **{k: v for k, v in results.items() if k != "History"}
    }

    df = pd.DataFrame([row])
    '''
    if output_file.exists():
        df.to_csv(output_file, mode="a", header=False, index=False)
    else:
        df.to_csv(output_file, index=False)
    '''
    if output_file.exists():

        columns = pd.read_csv(output_file, nrows=0).columns

        df = df.reindex(columns=columns)

        df.to_csv(
            output_file,
            mode="a",
            header=False,
            index=False
        )

    else:
        df.to_csv(output_file, index=False)

def save_history(
    history,
    dataset_name,
    strategy_name,
    mode,
    output_dir=RESULTS_DIR,
    budget=None,
    repetitions=None
):

    history_dir = Path(output_dir) / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    if budget is None:
        filename = f"{dataset_name}_{strategy_name}_{mode}.json"
    else:
        filename = (
            f"{dataset_name}_{strategy_name}_{int(budget*100)}_{mode}.json"
        )

    history_data = {
        "dataset": dataset_name,
        "strategy": strategy_name,
        "mode": mode,
        "budget": budget,
        **history
    }

    if repetitions is not None:
        history_data["repetitions"] = repetitions

    with open(history_dir / filename, "w") as f:
        json.dump(history_data, f, indent=4)

### Logs
logging.basicConfig(
    filename=LOGS_DIR / "experiment.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

error_logger = logging.getLogger("errors")
error_handler = logging.FileHandler("logs/errors.log")
error_handler.setLevel(logging.ERROR)

error_logger.addHandler(error_handler)

"""### Cálculo da média de múltiplas execuções do Random."""
def average_results(results_list):

    averaged = {}

    # Métricas numéricas
    metrics = [
        "Hamming Loss",
        "Exact Match",
        "F1_Macro",
        "F1_Micro",
        "Execution Time (s)",
        "Memory Usage (MB)",
        "Queried Instances",
        "Queries per Second",
        "Query Rate"
    ]

    for metric in metrics:
        averaged[metric] = np.mean(
            [r[metric] for r in results_list]
        )

    # Número de drifts
    averaged["Number of Drifts"] = np.mean(
        [r["Number of Drifts"] for r in results_list]
    )

    # Não existe uma média bem definida para os pontos de drift
    averaged["Drift Points"] = []

    # Média do histórico
    averaged_history = {}

    # Componentes que são iguais em todas as execuções
    averaged_history["progress"] = results_list[0]["History"]["progress"]
    
    # Média das posições e índices de query
    averaged_history["query_positions"] = (results_list[0]["History"]["query_positions"])
    averaged_history["query_indices"] = (results_list[0]["History"]["query_indices"])

    # Média das curvas
    for metric in ["hamming", "exact_match", "f1_macro", "f1_micro", "queries"]:

        values = np.array([
            r["History"][metric]
            for r in results_list
        ])

        averaged_history[metric] = np.mean(
            values,
            axis=0
        ).tolist()

    averaged["History"] = averaged_history

    averaged.update({
        key: np.nan
        for key in RandomizationDiagnostics().get_results()
    })

    return averaged

def save_random_queries(
    query_runs,
    dataset_name,
    budget,
    output_dir=RESULTS_DIR
):

    queries_dir = Path(output_dir) / "random_queries"
    queries_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "dataset": dataset_name,
        "strategy": "Random",
        "mode": "online",
        "budget": budget,
        "repetitions": len(query_runs),
        "runs": query_runs
    }

    filename = (
        f"{dataset_name}_Random_{int(budget * 100)}_queries.json"
    )

    with open(queries_dir / filename, "w") as f:
        json.dump(data, f, indent=4)
'''
"""### Elbow Method"""
k_values = range(2, 21)

elbow_results = {}

for dataset_name in dataset_paths.keys():

    elbow_results[dataset_name] = run_elbow_experiment(
        dataset_name=dataset_name,
        k_values=k_values,
        random_state=42,
        batch_size=100
    )
'''
"""### Loop principal"""
def run_experiment(
    dataset_name,
    strategy,
    model_class,
    mode="online",
    pool_size=None,
    block_size=None,
    random_seed=None,
    n_clusters=10
):

    print(f"Dataset: {dataset_name}")

    if random_seed is not None:
        np.random.seed(random_seed)
    
    if isinstance(strategy, (ClusterHardness, PoolClusterHardness)):

        strategy.randomization_rng = np.random.default_rng(
            random_seed
        )

        strategy.randomization_diagnostics = (
            RandomizationDiagnostics()
        )

    # carregar dados
    X, Y = load_multilabel_dataset(dataset_name)

    if isinstance(strategy, ClusterHardness):
        strategy.cluster_manager.n_labels = Y.shape[1]

    # split (para teste inicial)
    X_train, X_stream, Y_train, Y_stream = train_test_split(
        X,
        Y,
        test_size=0.70,
        shuffle=False
    )

    print(f"Train: {len(X_train)} | "f"Stream: {len(X_stream)}")

    n = len(X_stream)

    if block_size is None:
        block_size = min(100, n)

    # cálculo do orçamento
    if hasattr(strategy, "budget"):
        if mode == "pool":
            compute_pool_budget(strategy, n_instances=n, pool_size=pool_size)

        else:
            strategy.budget_limit = int(strategy.budget * n)

            print(f"Budget total: {strategy.budget_limit}")

    # checkpoints em %
    checkpoints = [
        max(1, round(n * pct / 100))
        for pct in range(10, 101, 10)
    ]

    strategy.total_seen = 0
    strategy.total_queried = 0

    # schema
    dummy_X = np.zeros((1, X.shape[1]))
    dummy_y = np.zeros(1)

    stream = NumpyStream(
        X=dummy_X,
        y=dummy_y
    )

    schema = stream.get_schema()

    # modelo principal
    model = BinaryRelevance(
        model_class=model_class,
        n_labels=Y.shape[1],
        schema=schema
    )

    # detector de drift
    adwin = ADWIN()

    drift_points = []

    # comitê para QBC
    committee = None

    if isinstance(
        strategy,
        (
            QueryByCommittee,
            PoolQueryByCommittee,
            ClusterHardnessQueryByCommittee,
            PoolClusterHardnessQueryByCommittee
        )
    ):
        committee = Committee(
            committee_configs=committee_configs,
            n_labels=Y.shape[1],
            schema=schema
        )

    uses_probabilities = isinstance(
        strategy,
        (
            UncertaintySampling, 
            PoolUncertaintySampling,
            ClusterHardnessUncertainty,
            PoolClusterHardnessUncertainty
        )
    )

    uses_committee = isinstance(
        strategy,
        (
            QueryByCommittee,
            PoolQueryByCommittee,
            ClusterHardnessQueryByCommittee,
            PoolClusterHardnessQueryByCommittee
        )
    )

    uses_cluster_hardness = isinstance(
        strategy,
        (ClusterHardness, PoolClusterHardness)
    )
    
    # ClusterHardness -> inicializa clusters e perfis de hardness antes de aprender a instância
    if uses_cluster_hardness:

        if strategy.cluster_manager.mode == "per_label":
            strategy.cluster_manager.n_labels = Y_train.shape[1]

        # GLOBAL: clusteriza os vetores de hardness e calcula centroides em X.
        if strategy.cluster_manager.mode == "global":

            offline_hardness = compute_offline_global_hardness(
                X_train,
                Y_train,
                k=strategy.k
            )

            strategy.cluster_manager.fit(
                X_train,
                hardness=offline_hardness
            )

            measures = ["JkDN", "CLS", "LSS", "LCI", "LDD"]
            cluster_labels = strategy.cluster_manager.model.labels_

            # Perfil inicial de cada cluster: média das cinco medidas.
            for cluster_id in range(strategy.cluster_manager.n_clusters_actual):
                cluster_mask = cluster_labels == cluster_id
                if not np.any(cluster_mask):
                        continue
                for j, measure in enumerate(measures):
                    strategy.update_hardness(
                        cluster_id,
                        float(np.mean(offline_hardness[cluster_mask, j])),
                        measure=measure
                    )

            # Cria um AdaptiveThreshold independente para cada medida.
            strategy.hardness_adaptive_thresholds = {
                measure: AdaptiveThreshold(
                    block_size=block_size,
                    budget=strategy.budget
                )
                for measure in measures
            }

            # Inicializa cada threshold usando os perfis offline dos clusters.
            for measure in measures:

                values = []

                for cluster_id in range(strategy.cluster_manager.n_clusters_actual):

                    value = strategy.get_hardness(
                        cluster_id,
                        measure=measure
                    )

                    if value is not None and np.isfinite(value):
                        values.append(value)

                if len(values) > 0:

                    strategy.hardness_adaptive_thresholds[measure].initialize(values)

                    strategy.hardness_thresholds[measure] = (
                        strategy.hardness_adaptive_thresholds[measure].get_threshold()
                    )

            # A fase offline é rotulada e pode inicializar a fila de histórico.
            # Fila limitada ao tamanho da fase offline.
            history_size = len(X_train)
            strategy.X_history = deque(maxlen=history_size)
            strategy.Y_history = deque(maxlen=history_size)
            strategy.X_history.extend(np.asarray(x).copy() for x in X_train)
            strategy.Y_history.extend(np.asarray(y).copy() for y in Y_train)
            strategy.label_counts = np.sum(Y_train, axis=0).astype(int)
            strategy.n_instances = len(Y_train)
            strategy.labelset_counts = Counter(
                tuple(np.where(row == 1)[0]) for row in Y_train
            )

            # Estatísticas per-label mantidas para compatibilidade, sem alterar
            # a lógica do modo per_label.
            strategy.class_counts = np.zeros(
                (Y_train.shape[1], 2), dtype=int
            )
            for row in Y_train:
                for label, value in enumerate(row):
                    strategy.class_counts[label, int(value)] += 1
            strategy.cb_n_instances = len(Y_train)

            print("Thresholds globais por medida:", {
                measure: threshold.threshold
                for measure, threshold in strategy.hardness_adaptive_thresholds.items()
            })

            n_hard = sum(
                strategy.is_hard_cluster(c)
                for c in range(strategy.cluster_manager.n_clusters_actual)
            )
            print(f"Clusters difíceis: {n_hard}/{strategy.cluster_manager.n_clusters_actual}")

        else:
            # PER_LABEL: mantém a clusterização original baseada em X_train.
            strategy.cluster_manager.fit(X_train)

        # Reinicializa os históricos somente no modo per_label.
        if strategy.cluster_manager.mode == "per_label":
            history_size = len(X_train)
            strategy.X_history = deque(maxlen=history_size)
            strategy.Y_history = deque(maxlen=history_size)

        # Estatísticas do CLS
        if strategy.cluster_manager.mode == "per_label":
            strategy.label_counts = np.zeros(
                Y_train.shape[1], dtype=int
            )
            strategy.n_instances = 0

            # Estatísticas do CB e MV
            strategy.class_counts = np.zeros(
                (Y_train.shape[1], 2), dtype=int
            )
            strategy.cb_n_instances = 0

            # Estatísticas do LSS
            strategy.labelset_counts = Counter()

        # Processamento sequencial inicial apenas para per_label.
        for i in range(len(X_train)) if strategy.cluster_manager.mode == "per_label" else []:

            x_train = X_train[i]
            y_train = Y_train[i]

            # GLOBAL: medidas multi-label
            if strategy.cluster_manager.mode == "global":

                # Calcula as cinco métricas
                hardness = compute_global_hardness(
                    x=x_train,
                    y=y_train,
                    X_history=strategy.X_history,
                    Y_history=strategy.Y_history,
                    label_counts=strategy.label_counts,
                    n_instances=strategy.n_instances,
                    labelset_counts=strategy.labelset_counts,
                    k=strategy.k
                )

                # Inicializa o hardness nos clusters
                for measure, value in hardness.items():

                    if value is not None and np.isfinite(value):

                        strategy.initialize_hardness(
                            x_train,
                            value,
                            measure=measure
                        )

                # Atualiza as estatísticas após os cálculos
                strategy.update_cls_statistics(y_train)
                strategy.update_lss_statistics(y_train)

            # PER_LABEL: medidas single-label
            else:

                kdn = compute_kdn(
                    x_train,
                    y_train,
                    strategy.X_history,
                    strategy.Y_history,
                    k=strategy.k
                )

                cb_values = compute_cb(
                    y=y_train,
                    class_counts=strategy.class_counts,
                    n_instances=strategy.cb_n_instances
                )

                mv = compute_mv(
                    y_train,
                    class_counts=strategy.class_counts,
                    n_instances=strategy.cb_n_instances
                )

                hardness = {
                    "kDN": kdn,
                    "CB": cb_values,
                    "MV": mv
                }

                for measure, values in hardness.items():

                    if values is not None:

                        strategy.initialize_hardness(
                            x_train,
                            values,
                            measure=measure
                        )

            # A instância atual passa a integrar o histórico somente depois dos cálculos
            append_labeled_instance(strategy, x_train, y_train)

        print(
            f"Clusters inicializados: "
            f"{strategy.cluster_manager.n_clusters_actual}"
        )

    # treinamento inicial (_% do dataset)
    for i in range(len(X_train)):

        x_train = X_train[i]
        y_train = Y_train[i]

        #if mode == "pool" and isinstance(strategy, PoolClusterHardness):
            #print("DEBUG POOL:", type(x_train), np.shape(x_train), type(y_train), np.shape(y_train), y_train)

        # aprende depois da avaliação
        model.train(
            x_train,
            y_train
        )

        if committee is not None:

            committee.train(
                x_train,
                y_train
            )

    # inicialização do threshold adaptativo
    # Cluster-Hardness + Query-by-Committee
    if (
        mode == "online"
        and isinstance(
            strategy,
            ClusterHardnessQueryByCommittee
        )
    ):

        scores = []

        for x in X_train:

            predictions = committee.predict_all(x)

            cluster_info = strategy.cluster_manager.get_cluster(x)

            hardness = strategy.get_score(cluster_info)

            disagreement = compute_vote_entropy(
                predictions
            )

            score = strategy.compute_score(
                hardness,
                disagreement
            )

            scores.append(score)

        if len(scores) > 0:

            strategy.adaptive_threshold.initialize(scores)

            print(
                "ClusterHardness + QBC threshold inicial:",
                strategy.adaptive_threshold.get_threshold()
            )


    # Cluster-Hardness + Uncertainty
    elif (
        mode == "online"
        and isinstance(
            strategy,
            ClusterHardnessUncertainty
        )
    ):

        scores = []

        for x in X_train:

            cluster_info = strategy.cluster_manager.get_cluster(x)

            hardness = strategy.get_score(cluster_info)

            probabilities = model.predict_proba(x)

            uncertainty = compute_uncertainty(
                probabilities
            )

            score = strategy.compute_score(
                hardness,
                uncertainty
            )

            scores.append(score)

        if len(scores) > 0:

            strategy.adaptive_threshold.initialize(scores)

            print(
                "ClusterHardness + Uncertainty threshold inicial:",
                strategy.adaptive_threshold.get_threshold()
            )


    # Query-by-Committee
    elif (
        mode == "online"
        and isinstance(
            strategy,
            QueryByCommittee
        )
    ):

        scores = []

        for x in X_train:

            predictions = committee.predict_all(x)

            score = compute_vote_entropy(
                predictions
            )

            scores.append(score)

        if len(scores) > 0:

            strategy.adaptive_threshold.initialize(scores)

    # Uncertainty Sampling
    elif (
        mode == "online"
        and isinstance(
            strategy,
            UncertaintySampling
        )
    ):

        scores = []

        for x in X_train:

            probabilities = model.predict_proba(x)

            score = compute_uncertainty(
                probabilities
            )

            scores.append(score)

        if len(scores) > 0:

            strategy.adaptive_threshold.initialize(scores)


    # Cluster-Hardness
    
    # Cluster-Hardness
    elif (
        mode == "online"
        and type(strategy) is ClusterHardness
        and strategy.cluster_manager.mode == "per_label"
    ):

        scores = []

        for x in X_train:

            cluster_info = strategy.cluster_manager.get_cluster(x)

            score = strategy.get_score(cluster_info)

            scores.append(score)

        if len(scores) > 0:

            strategy.adaptive_threshold.initialize(scores)

            print(
                "ClusterHardness threshold inicial:",
                strategy.adaptive_threshold.get_threshold()
            )

    # tempo inicial
    start_time = time.time()

    # memória inicial
    process = psutil.Process(os.getpid())
    memory_before = process.memory_info().rss / 1024**2

    # métricas
    hamming_scores = []
    exact_match_scores = []
    f1_macro_scores = []
    f1_micro_scores = []

    # análise da correlação entre hardness e erro
    hardness_error_rows = []

    # histórico opara gráficos
    history = {
        "progress": [],
        "hamming": [],
        "exact_match": [],
        "f1_macro": [],
        "f1_micro": [],
        "queries": [],
        "query_positions": [],
        "query_indices": [],
        "evaluated": []
    }

    # pool (apenas para modo pool)
    if mode == "pool":
        pool = Pool(pool_size)

    # armazena scores usados para threshold adaptativo
    block_scores = []

    # loop prequential (70% do dataset)
    for i in range(len(X_stream)):
        x = X_stream[i]
        y = Y_stream[i]

        # previsão do modelo principal
        y_pred = model.predict(x)

        # probabilidades do modelo principal
        probs = None

        if uses_probabilities:
            probs = model.predict_proba(x)

            if (
                mode == "online"
                and isinstance(strategy, UncertaintySampling)
            ):
                score = compute_uncertainty(probs)
                block_scores.append(score)

        # previsões do comitê
        committee_predictions = None

        if uses_committee:
            committee_predictions = committee.predict_all(x)

            if (
                mode == "online"
                and not isinstance(
                    strategy,
                    ClusterHardnessQueryByCommittee
                )
            ):
                score = compute_vote_entropy(committee_predictions)
                block_scores.append(score)
        
        # Registra os perfis de hardness disponíveis no momento da chegada.
        if (
            uses_cluster_hardness
            and strategy.cluster_manager.mode == "global"
        ):
            record_global_hardness_observation(strategy, x)
        
        # métricas
        ham = hamming_loss(y, y_pred)

        exact = int(np.array_equal(y, y_pred))

        f1_macro = f1_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        )

        f1_micro = f1_score(
            y,
            y_pred,
            average="micro",
            zero_division=0
        )

        hamming_scores.append(ham)
        exact_match_scores.append(exact)
        f1_macro_scores.append(f1_macro)
        f1_micro_scores.append(f1_micro)

        # Registra hardness bruto e erro prequential por instância
        if uses_cluster_hardness:

            if mode == "online":
                cluster_info = strategy.cluster_manager.get_cluster(x)
                hardness = strategy.get_score(cluster_info)
            else:
                hardness = strategy.get_score(x)

            #hardness_corr_scores.append(hardness)
            #error_corr_scores.append(ham)

            hardness_error_rows.append({
                "Dataset": dataset_name,
                "Strategy": type(strategy).__name__,
                "Mode": mode,
                "Budget": getattr(strategy, "budget", None),
                "Cluster Mode": strategy.cluster_manager.mode,
                "Clustering Data": strategy.cluster_manager.clustering_data,
                "Sigma": getattr(strategy, "randomization_sigma", None),
                "K": strategy.cluster_manager.n_clusters,
                "QBC Weight": getattr(strategy, "qbc_weight", None),
                "Uncertainty Weight": getattr(strategy, "uncertainty_weight", None),
                "Stream Index": i,
                "Hardness": hardness,
                "Hamming Loss": ham
            })

        # detector de drift
        adwin.add_element(ham)

        if adwin.detected_change():
            drift_points.append(i)

        # salvar histórico nos checkpoints
        if (i + 1) in checkpoints:
            history["progress"].append(round(100 * (i + 1) / n))

            if len(hamming_scores) > 0:
                history["hamming"].append(np.mean(hamming_scores))
                history["exact_match"].append(np.mean(exact_match_scores))
                history["f1_macro"].append(np.mean(f1_macro_scores))
                history["f1_micro"].append(np.mean(f1_micro_scores))

            else:
                history["hamming"].append(np.nan)
                history["exact_match"].append(np.nan)
                history["f1_macro"].append(np.nan)
                history["f1_micro"].append(np.nan)

            history["queries"].append(strategy.total_queried)
            history["evaluated"].append(len(hamming_scores))

        # Active Learning
        # ONLINE
        if mode == "online":
            queried = strategy.query(
                x=x,
                y_pred=y_pred,
                probabilities=probs,
                committee_predictions=committee_predictions,
                committee_probabilities=None
            )
            
            if uses_cluster_hardness and strategy.last_score is not None: 
                block_scores.append(strategy.last_score)

            if queried:
                # salva a posição exata da query no stream
                history["query_positions"].append(
                    round(100 * (i + 1) / n, 2)
                )

                history["query_indices"].append(i)

                # atualiza hardness usando o erro PRE-TREINO
                if uses_cluster_hardness:

                    strategy.update_after_query(
                        x=x,
                        y_true=y,
                        #y_pred=y_pred
                    )

                model.train(x, y)

                if committee is not None:
                    committee.train(x, y)
            
            # Atualizar threshold apenas ao final do bloco.
            if (
                mode == "online"
                and isinstance(strategy, (UncertaintySampling, QueryByCommittee, ClusterHardness))
                and not (
                    type(strategy) is ClusterHardness
                    and strategy.cluster_manager.mode == "global"
                )
                and (i + 1) % block_size == 0
            ):

                print(f"Bloco finalizado: {i+1}")

                print(f"Scores usados: {len(block_scores)}")

                print(f"Threshold antigo: {strategy.adaptive_threshold.get_threshold()}")

                strategy.adaptive_threshold.update_block(block_scores)

                print(f"Threshold novo: {strategy.adaptive_threshold.get_threshold()}")

                block_scores = []

            # Atualizar threshold apenas ao final do bloco.
            if (
                uses_cluster_hardness
                and strategy.cluster_manager.mode == "global"
                and (i + 1) % block_size == 0
            ):

                print(
                    f"\n=== Atualização dos thresholds | "
                    f"Após {i + 1} instâncias ==="
                )

                update_global_hardness_thresholds(strategy)

        # POOL
        else:
            pool.add(
                x=x,
                y=y,
                y_pred=y_pred,
                probabilities=probs,
                committee_predictions=committee_predictions,
                stream_index=i
            )

            if pool.is_full():
                selected = strategy.query_pool(pool)

                selected = sorted(
                    selected,
                    key=lambda idx: pool.instances[idx]["stream_index"]
                )

                for idx in selected:
                    inst = pool.instances[idx]

                    history["query_positions"].append(
                        round(100 * (inst["stream_index"] + 1) / n, 2)
                    )

                    history["query_indices"].append( inst["stream_index"] )

                    if isinstance(strategy, PoolClusterHardness):

                        strategy.update_after_query(
                            x=inst["x"],
                            y_true=inst["y"]
                        )

                    model.train(inst["x"], inst["y"])

                    if committee is not None:
                        committee.train(inst["x"], inst["y"])
                
                # Atualiza os centróides enquanto houver orçamento
                if (
                    isinstance(strategy, PoolClusterHardness)
                    and strategy.total_queried < strategy.budget_limit
                ):
                    for inst in pool.instances:
                        strategy.cluster_manager.update(inst["x"])
                
                # Atualiza os thresholds após processar o bloco completo.
                if (
                    uses_cluster_hardness
                    and strategy.cluster_manager.mode == "global"
                    and (i + 1) % block_size == 0
                ):

                    print(
                        f"\n=== Atualização dos thresholds | "
                        f"Após {i + 1} instâncias ==="
                    )

                    update_global_hardness_thresholds(strategy)

                pool.clear()

    if mode == "pool" and len(pool) > 0:
        selected = strategy.query_pool(pool)

        selected = sorted(
            selected,
            key=lambda idx: pool.instances[idx]["stream_index"]
        )

        for idx in selected:
            inst = pool.instances[idx]

            history["query_positions"].append(
                round(100 * (inst["stream_index"] + 1) / n, 2)
            )

            history["query_indices"].append( inst["stream_index"] )

            if isinstance(strategy, PoolClusterHardness):
                strategy.update_after_query(
                    x=inst["x"],
                    y_true=inst["y"]
                )

            model.train(inst["x"], inst["y"])

            if committee is not None:
                committee.train(inst["x"], inst["y"])

    if (
        mode == "online"
        and isinstance(strategy, (UncertaintySampling, QueryByCommittee, ClusterHardness))
        and not (
            type(strategy) is ClusterHardness
            and strategy.cluster_manager.mode == "global"
        )
        and len(block_scores) > 0
    ):
        strategy.adaptive_threshold.update_block(block_scores)

    # tempo final
    end_time = time.time()
    execution_time = end_time - start_time

    # memória final
    memory_after = process.memory_info().rss / 1024**2

    memory_usage = max(
        0,
        memory_after - memory_before
    )

    # consultas por segundo
    queries_per_second = (
        strategy.total_queried / execution_time
        if execution_time > 0
        else 0
    )

    # proporção de instâncias consultadas
    query_rate = (
        strategy.total_queried / strategy.total_seen
        if strategy.total_seen > 0
        else 0
    )

    # Correlação entre Instance Hardness e erro
    if hardness_error_rows:

        hardness_df = pd.DataFrame(hardness_error_rows)

        rho_spearman, p_value = spearmanr(
            hardness_df["Hardness"],
            hardness_df["Hamming Loss"],
            nan_policy="omit"
        )

        # Salvar dados por instância
        instances_file = RESULTS_DIR / "hardness_error_instances.csv"

        hardness_df.to_csv(
            instances_file,
            mode="a" if instances_file.exists() else "w",
            header=not instances_file.exists(),
            index=False
        )

        # Salvar resumo da correlação
        summary_file = RESULTS_DIR / "hardness_error_summary.csv"

        summary_df = pd.DataFrame([{
            "Dataset": dataset_name,
            "Strategy": type(strategy).__name__,
            "Mode": mode,
            "Budget": getattr(strategy, "budget", None),
            "Cluster Mode": strategy.cluster_manager.mode,
            "Clustering Data": strategy.cluster_manager.clustering_data,
            "Sigma": getattr(strategy, "randomization_sigma", None),
            "K": strategy.cluster_manager.n_clusters,
            "QBC Weight": getattr(strategy, "qbc_weight", None),
            "Uncertainty Weight": getattr(strategy, "uncertainty_weight", None),
            "N Instances": len(hardness_df),
            "Spearman": rho_spearman,
            "P-value": p_value
        }])

        summary_df.to_csv(
            summary_file,
            mode="a" if summary_file.exists() else "w",
            header=not summary_file.exists(),
            index=False
        )

        print("\nCorrelação entre Instance Hardness e Hamming Loss")
        print(f"Spearman: {rho_spearman:.4f}")
        print(f"p-valor: {p_value:.6f}")
        print(f"Instâncias analisadas: {len(hardness_df)}")
        print(f"Dados salvos em: {RESULTS_DIR}")

    else:
        rho_spearman = np.nan
        p_value = np.nan

        print("\nNão há instâncias suficientes para calcular a correlação.")

    print("proba_stats:", model.proba_stats)

    # resultados finais
    results = {
        "Hamming Loss": np.mean(hamming_scores),
        "Exact Match": np.mean(exact_match_scores),
        "F1_Macro": np.mean(f1_macro_scores),
        "F1_Micro": np.mean(f1_micro_scores),
        "Execution Time (s)": execution_time,
        "Memory Usage (MB)": memory_usage,
        "Queried Instances": strategy.total_queried,
        "Queries per Second": queries_per_second,
        "Query Rate": query_rate,
        "Drift Points": drift_points,
        "Number of Drifts": len(drift_points),
        "History": history
    }

    ###
    if isinstance(strategy, (ClusterHardness, PoolClusterHardness)):

        results.update(
            strategy.randomization_diagnostics.get_results()
        )

    else:

        results.update({
            key: np.nan
            for key in RandomizationDiagnostics().get_results()
        })
    ###
    print(results)
    
    return results

"""### Rodando os 10 datasets"""

all_results_online = {}

budgets = [0.60]#[0.10, 0.20, 0.30, 0.40, 0.50]

block_size = 100

sigmas = [0.0, 0.1, 0.25, 0.5]

cluster_configs = [
    ("global", "X"),
    ("global", "hardness"),
    ("global", "combined"),
    ("per_label", "hardness")
]

k_values = {
    "birds": [5],
    "emotions": [7],
    "flags": [5],
    "scene": [6],
    "SynHPGrad": [5],
    "SynHPInc": [10],
    "water-quality": [8],
    "yeast": [7]
}

logging.info("===== START ONLINE EXPERIMENT =====")

for dataset_name in dataset_paths.keys():

    all_results_online[dataset_name] = {}

    # Estratégias sem budget
    fixed_strategies = {
        "NoQuery": NoQuery(),
        "FullSupervision": FullSupervision()
    }

    for strategy_name, strategy in fixed_strategies.items():

        print(f"\nDataset: {dataset_name}")
        print(f"Strategy: {strategy_name}")
        
        logging.info(f"START | Dataset={dataset_name} | Strategy={strategy_name} | Budget=None")

        try:
            results = run_experiment(
                dataset_name,
                strategy,
                model_class=AdaptiveRandomForestClassifier,
                mode="online",
                random_seed=42
            )

            all_results_online[dataset_name][strategy_name] = results

            save_result(
                dataset=dataset_name,
                strategy=strategy_name,
                budget=None,
                mode="online",
                results=results
            )

            save_history(
                history=results["History"],
                dataset_name=dataset_name,
                strategy_name=strategy_name,
                mode="online",
                output_dir=RESULTS_DIR,
                budget=None
            )

            logging.info(
                f"FINISHED | Dataset={dataset_name} | "
                f"Strategy={strategy_name} | Budget=None"
            )
        
        except Exception as e:
                print(f"Erro em {dataset_name} - {strategy_name} - sem budget")
                print(e)

                error_logger.exception(
                    f"ERROR | Dataset={dataset_name} | "
                    f"Strategy={strategy_name} | Budget=None"
                )


    # Estratégias com budget
    for budget in budgets:

        strategies = {
            "Random": RandomSampling(budget=budget),

            "Uncertainty": UncertaintySampling(
                adaptive_threshold=AdaptiveThreshold(block_size=block_size, budget=budget),
                budget=budget,
            ),
            
            "QBC": QueryByCommittee(
                adaptive_threshold=AdaptiveThreshold(block_size=block_size, budget=budget),
                budget=budget,
                warmup=0
            )
        }

        for strategy_name, strategy in strategies.items():

            print(f"\nDataset: {dataset_name}")
            print(f"Strategy: {strategy_name} | Budget: {int(budget*100)}%")
            
            logging.info(f"START | Dataset={dataset_name} | Strategy={strategy_name} | Budget={budget}")

            try:
                if strategy_name == "Random":

                    all_runs = []
                    query_runs = []

                    for seed in range(5):

                        strategy = RandomSampling(budget=budget)

                        results = run_experiment(
                            dataset_name,
                            strategy,
                            model_class=AdaptiveRandomForestClassifier,
                            mode="online",
                            random_seed=seed
                        )

                        all_runs.append(results)
                        query_runs.append({
                            "queries": results["History"]["queries"],
                            "query_positions": results["History"]["query_positions"],
                            "query_indices": results["History"]["query_indices"]
                        })

                    results = average_results(all_runs)
                
                if strategy_name == "Random":
                    save_random_queries(
                        query_runs=query_runs,
                        dataset_name=dataset_name,
                        budget=budget,
                        output_dir=RESULTS_DIR
                    )

                else:

                    results = run_experiment(
                        dataset_name,
                        strategy,
                        model_class=AdaptiveRandomForestClassifier,
                        mode="online"
                    )

                key = f"{strategy_name}_{int(budget*100)}%"
                all_results_online[dataset_name][key] = results

                save_result(
                    dataset=dataset_name,
                    strategy=strategy_name,
                    budget=budget,
                    mode="online",
                    results=results
                )

                save_history(
                    history=results["History"],
                    dataset_name=dataset_name,
                    strategy_name=strategy_name,
                    mode="online",
                    output_dir=RESULTS_DIR,
                    budget=budget,
                    repetitions=5 if strategy_name == "Random" else None
                )

                if strategy_name == "Random":
                    save_random_queries(
                        query_runs=query_runs,
                        dataset_name=dataset_name,
                        budget=budget,
                        output_dir=RESULTS_DIR
                    )

                logging.info(
                    f"FINISHED | Dataset={dataset_name} | "
                    f"Strategy={strategy_name} | Budget={budget}"
                )

            except Exception as e:
                print(f"Erro em {dataset_name} - {strategy_name} - {budget}")
                print(e)

                error_logger.exception(
                    f"ERROR | Dataset={dataset_name} | "
                    f"Strategy={strategy_name} | Budget={budget}"
                )

        # ClusterHardness: testa os diferentes valores de K e modos
        for cluster_mode, clustering_data in cluster_configs:

            for k in k_values.get(dataset_name, [10]):

                for sigma in sigmas:

                    strategies = {
                        "ClusterHardness": ClusterHardness(
                            adaptive_threshold=AdaptiveThreshold(
                                block_size=block_size,
                                budget=budget
                            ),
                            budget=budget,
                            cluster_manager=ClusterManager(
                                n_clusters=k,
                                random_state=42,
                                mode=cluster_mode,
                                clustering_data=clustering_data
                            ),
                            alpha=0.5,
                            randomization_sigma=sigma
                        ),

                        "ClusterHardnessUncertainty": ClusterHardnessUncertainty(
                            adaptive_threshold=AdaptiveThreshold(
                                block_size=block_size,
                                budget=budget
                            ),
                            budget=budget,
                            cluster_manager=ClusterManager(
                                n_clusters=k,
                                random_state=42,
                                mode=cluster_mode,
                                clustering_data=clustering_data
                            ),
                            alpha=0.5,
                            randomization_sigma=sigma,
                            uncertainty_weight=0.5
                        ),

                        "ClusterHardnessQBC": ClusterHardnessQueryByCommittee(
                            adaptive_threshold=AdaptiveThreshold(
                                block_size=block_size,
                                budget=budget
                            ),
                            budget=budget,
                            cluster_manager=ClusterManager(
                                n_clusters=k,
                                random_state=42,
                                mode=cluster_mode,
                                clustering_data=clustering_data
                            ),
                            alpha=0.5,
                            randomization_sigma=sigma,
                            qbc_weight=0.50
                        )
                    }

                    data_suffix = (
                        f"_{clustering_data}"
                        if cluster_mode == "global"
                        else ""
                    )

                    for strategy_name, strategy in strategies.items():

                        print(f"\nDataset: {dataset_name}")
                        print(
                            f"Strategy: {strategy_name} | "
                            f"Mode: {cluster_mode} | "
                            f"Data: {clustering_data} | "
                            f"K: {k} | "
                            f"Budget: {int(budget*100)}%"
                        )

                        logging.info(
                            f"START | Dataset={dataset_name} | "
                            f"Strategy={strategy_name} | "
                            f"Mode={cluster_mode} | "
                            f"Data={clustering_data} | "
                            f"K={k} | Budget={budget}"
                        )

                        try:

                            results = run_experiment(
                                dataset_name,
                                strategy,
                                model_class=AdaptiveRandomForestClassifier,
                                mode="online",
                                random_seed=42
                            )

                            strategy_id = (
                                f"{strategy_name}_{cluster_mode}"
                                f"{data_suffix}_K{k}_sigma{sigma}"
                            )

                            key = f"{strategy_id}_{int(budget*100)}%"

                            all_results_online[dataset_name][key] = results

                            save_result(
                                dataset=dataset_name,
                                strategy=strategy_id,
                                budget=budget,
                                mode="online",
                                results=results
                            )

                            save_history(
                                history=results["History"],
                                dataset_name=dataset_name,
                                strategy_name=strategy_id,
                                mode="online",
                                output_dir=RESULTS_DIR,
                                budget=budget
                            )

                            logging.info(
                                f"FINISHED | Dataset={dataset_name} | "
                                f"Strategy={strategy_name} | "
                                f"Mode={cluster_mode} | "
                                f"Data={clustering_data} | "
                                f"K={k} | Budget={budget}"
                            )

                        except Exception as e:

                            print(
                                f"Erro em {dataset_name} - "
                                f"{strategy_name} - Mode={cluster_mode} - "
                                f"Data={clustering_data} - K={k} - {budget}"
                            )
                            print(e)

                            error_logger.exception(
                                f"ERROR | Dataset={dataset_name} | "
                                f"Strategy={strategy_name} | "
                                f"Mode={cluster_mode} | "
                                f"Data={clustering_data} | "
                                f"K={k} | Budget={budget}"
                            )

all_results_pool = {}

budgets = [0.60]#[0.10, 0.20, 0.30, 0.40, 0.50]

pool_size = 100

cluster_configs = [
    ("global", "X"),
    ("global", "hardness"),
    ("global", "combined"),
    ("per_label", "hardness")
]

k_values = {
    "birds": [5],
    "emotions": [7],
    "flags": [5],
    "scene": [6],
    "SynHPGrad": [5],
    "SynHPInc": [10],
    "water-quality": [8],
    "yeast": [7]
}

logging.info("===== START POOL EXPERIMENT =====")

for dataset_name in dataset_paths.keys():

    all_results_pool[dataset_name] = {}

    for budget in budgets:

        # Estratégias que NÃO dependem de K

        strategies = {
            "PoolRandom": PoolRandomSampling(budget=budget),
            "PoolUncertainty": PoolUncertaintySampling(budget=budget),
            "PoolQBC": PoolQueryByCommittee(budget=budget)
        }

        for strategy_name, strategy in strategies.items():

            print(f"\nDataset: {dataset_name}")
            print(f"Strategy: {strategy_name} | Budget: {int(budget*100)}%")
                
            logging.info(f"START | Dataset={dataset_name} | Strategy={strategy_name} | Budget={budget}")

            try:
                if strategy_name == "PoolRandom":

                    all_runs = []

                    for seed in range(5):

                        strategy = PoolRandomSampling(budget=budget)

                        results = run_experiment(
                            dataset_name,
                            strategy,
                            model_class=AdaptiveRandomForestClassifier,
                            mode="pool",
                            pool_size=pool_size,
                            random_seed=seed
                        )

                        all_runs.append(results)

                    results = average_results(all_runs)

                else:

                    results = run_experiment(
                    dataset_name,
                    strategy,
                    model_class=AdaptiveRandomForestClassifier,
                    mode="pool",
                    pool_size=pool_size
                )

                key = f"{strategy_name}_{int(budget*100)}%"
                all_results_pool[dataset_name][key] = results

                save_result(
                    dataset=dataset_name,
                    strategy=strategy_name,
                    budget=budget,
                    mode="pool",
                    results=results
                )

                save_history(
                    history=results["History"],
                    dataset_name=dataset_name,
                    strategy_name=strategy_name,
                    mode="pool",
                    output_dir=RESULTS_DIR,
                    budget=budget,
                    repetitions=5 if strategy_name == "PoolRandom" else None
                )

                logging.info(
                    f"FINISHED | Dataset={dataset_name} | "
                    f"Strategy={strategy_name} | Budget={budget}"
                )

            except Exception as e:
                print(f"Erro em {dataset_name} - {strategy_name} - {budget}")
                print(e)
                    
                error_logger.exception(
                    f"ERROR | Dataset={dataset_name} | "
                    f"Strategy={strategy_name} | Budget={budget}"
                )
        
        # PoolClusterHardness: testa os diferentes valores de K e representações
        for cluster_mode, clustering_data in cluster_configs:

            for k in k_values.get(dataset_name, [10]):

                for sigma in sigmas:

                    pool_strategies = {
                        "PoolClusterHardness": PoolClusterHardness,
                        "PoolClusterHardnessUncertainty": PoolClusterHardnessUncertainty,
                        "PoolClusterHardnessQBC": PoolClusterHardnessQueryByCommittee
                    }

                    for strategy_name, strategy_class in pool_strategies.items():

                        print(f"\nDataset: {dataset_name}")
                        print(
                            f"Strategy: {strategy_name} | "
                            f"Mode: {cluster_mode} | "
                            f"Data: {clustering_data} | "
                            f"K: {k} | "
                            f"Budget: {int(budget*100)}%"
                        )

                        logging.info(
                            f"START POOL | Dataset={dataset_name} | "
                            f"Strategy={strategy_name} | "
                            f"Mode={cluster_mode} | "
                            f"Data={clustering_data} | "
                            f"K={k} | Budget={budget}"
                        )

                        try:

                            # ClusterManager
                            cluster_manager = ClusterManager(
                                n_clusters=k,
                                random_state=42,
                                mode=cluster_mode,
                                clustering_data=clustering_data
                            )

                            # Hardness
                            hardness = {}

                            if strategy_name == "PoolClusterHardness":

                                strategy = PoolClusterHardness(
                                    budget=budget,
                                    cluster_manager=cluster_manager,
                                    hardness=hardness,
                                    alpha=0.5,
                                    randomization_sigma=sigma  
                                )

                            elif strategy_name == "PoolClusterHardnessUncertainty":

                                strategy = PoolClusterHardnessUncertainty(
                                    budget=budget,
                                    cluster_manager=cluster_manager,
                                    hardness=hardness,
                                    alpha=0.5,
                                    randomization_sigma=sigma,
                                    uncertainty_weight=0.5
                                )

                            else:

                                qbc_weight = {
                                    "PoolClusterHardnessQBC": 0.50
                                }[strategy_name]

                                strategy = PoolClusterHardnessQueryByCommittee(
                                    budget=budget,
                                    cluster_manager=cluster_manager,
                                    hardness=hardness,
                                    alpha=0.5,
                                    randomization_sigma=sigma,
                                    qbc_weight=qbc_weight
                                )

                            results = run_experiment(
                                dataset_name,
                                strategy,
                                model_class=AdaptiveRandomForestClassifier,
                                mode="pool",
                                pool_size=pool_size,
                                random_seed=42
                            )

                            data_suffix = (
                                f"_{clustering_data}"
                                if cluster_mode == "global"
                                else ""
                            )

                            strategy_id = (
                                f"{strategy_name}_{cluster_mode}"
                                f"{data_suffix}_K{k}_sigma{sigma}"
                            )

                            key = f"{strategy_id}_{int(budget*100)}%"

                            all_results_pool[dataset_name][key] = results

                            save_result(
                                dataset=dataset_name,
                                strategy=strategy_id,
                                budget=budget,
                                mode="pool",
                                results=results
                            )

                            save_history(
                                history=results["History"],
                                dataset_name=dataset_name,
                                strategy_name=strategy_id,
                                mode="pool",
                                output_dir=RESULTS_DIR,
                                budget=budget
                            )

                            logging.info(
                                f"FINISHED POOL | Dataset={dataset_name} | "
                                f"Strategy={strategy_name} | "
                                f"Mode={cluster_mode} | "
                                f"Data={clustering_data} | "
                                f"K={k} | Budget={budget}"
                            )

                        except Exception as e:

                            print(
                                f"Erro em {dataset_name} - "
                                f"{strategy_name} - Mode={cluster_mode} - "
                                f"Data={clustering_data} - K={k} - {budget}"
                            )
                            print(e)

                            error_logger.exception(
                                f"ERROR POOL | Dataset={dataset_name} | "
                                f"Strategy={strategy_name} | "
                                f"Mode={cluster_mode} | "
                                f"Data={clustering_data} | "
                                f"K={k} | Budget={budget}"
                            )

logging.info("===== ALL EXPERIMENTS FINISHED =====")