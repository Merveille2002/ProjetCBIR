#  Projet CBIR – Recherche d’Images Basée sur le Contenu

##  Description
Ce projet implémente un système de **recherche d’images basée sur le contenu (CBIR)**.  
L’utilisateur peut téléverser une image, et le système retourne les images les plus similaires à partir d’un dataset d’animaux.

Le projet combine :
- traitement d’image
- extraction de caractéristiques
- apprentissage automatique (Machine Learning)
- interface web interactive

---

##  Étapes de développement

###  1. Préparation du dataset
Les images sont organisées dans le dossier `dataset/`.  
Chaque sous-dossier correspond à une classe (ex : dog, deer, crow, etc.).

---

### 2. Extraction des caractéristiques
Trois descripteurs sont utilisés :

- **GLCM** : texture de l’image  
- **Haralick** : caractéristiques avancées  
- **BiT (LBP)** : motifs locaux  

Les descripteurs sont **concaténés** pour former un vecteur complet.

Les données sont sauvegardées dans :features/X.npy
features/y.npy


---

### 3. Classification
Trois modèles sont entraînés :

- Random Forest  
- Decision Tree  
- SVM  

Les données sont séparées :
- 80% entraînement  
- 20% test  

Les performances sont évaluées avec :
- Accuracy  
- Precision  
- Recall  
- F1-score  
- Matrice de confusion  

Le meilleur modèle est sélectionné et sauvegardé avec **pickle** :model/model.pkl


---

###  4. CBIR (Recherche d’images)
Pour une image requête :

1. Extraction des caractéristiques  
2. Prédiction de la classe  
3. Filtrage des images de cette classe  
4. Calcul de similarité avec :
   - Distance Euclidienne  
   - Distance Canberra  
   - Distance Cosinus  

Les images les plus similaires sont affichées.

---

###  5. Application Web
L’application est développée avec **Streamlit**.

Fonctionnalités :
- Téléversement d’image  
- Choix du nombre d’images similaires  
- Choix de la mesure de distance  
- Affichage des résultats  
- Authentification utilisateur  

---

##  Authentification

Identifiants :
Utilisateur : admin
Mot de passe : 1234


---

##  Instructions d’exécution

```bash
pip install -r requirements.txt

python extraction.py

python classification.py

streamlit run app.py