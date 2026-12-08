import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.model_selection import KFold
from tensorflow import keras

# Variáveis
json_file = "vertebral_images.json"
checkpoint_folder = "./checkpoints"
output_folder = "./output"

k = 5
freeze = 0.3
dense = 128
dropout = 0.1
batch_size = 64
epochs = 60
height, width, channels = (128, 128, 3)

# Carregar a base de imagens
file = open(json_file, "r", encoding="utf-8")
json_content = file.read()
file.close()

image_base = json.loads(json_content)
vertebral_bodies = np.array(list(image_base.keys()))

# Embaralhar a ordem dos dados
np.random.seed(42)
np.random.shuffle(vertebral_bodies)

# Métricas customizadas
def test_accuracy(y_true, y_pred):
	# Aplicar o limiar nas previsões
	y_pred = tf.cast(y_pred > 0.5, y_true.dtype)
	
	# Calcular o valor da acurácia
	valid_predictions = tf.reduce_sum(tf.cast(tf.equal(y_true, y_pred), y_true.dtype))
	total = tf.cast(tf.shape(y_true)[0], y_true.dtype)
	
	return valid_predictions / total

def f1_score(y_true, y_pred):
	# Aplicar o limiar nas previsões
	y_pred = tf.cast(y_pred > 0.5, y_true.dtype)
	
	# Calcular o valor da medida F1
	true_positives = tf.reduce_sum(tf.bitwise.bitwise_and(y_true, y_pred))
	wrong_predictions = tf.reduce_sum(tf.cast(tf.logical_not(tf.equal(y_true, y_pred)), y_true.dtype))
	
	return 2 * true_positives / (2 * true_positives + wrong_predictions)

def specificity(y_true, y_pred):
	# Aplicar o limiar nas previsões
	y_pred = tf.cast(y_pred > 0.5, y_true.dtype)
	
	# Calcular o valor da especificidade
	true_negatives = tf.reduce_sum(tf.bitwise.bitwise_and(1 - y_true, 1 - y_pred))
	total_negatives = tf.reduce_sum(1 - y_true)
	
	return true_negatives / total_negatives

def sensitivity(y_true, y_pred):
	# Aplicar o limiar nas previsões
	y_pred = tf.cast(y_pred > 0.5, y_true.dtype)
	
	# Calcular o valor da sensibilidade
	true_positives = tf.reduce_sum(tf.bitwise.bitwise_and(y_true, y_pred))
	total_positives = tf.reduce_sum(y_true)
	
	return true_positives / total_positives

def precision(y_true, y_pred):
	# Aplicar o limiar nas previsões
	y_pred = tf.cast(y_pred > 0.5, y_true.dtype)
	
	# Calcular o valor da precisão
	true_positives = tf.reduce_sum(tf.bitwise.bitwise_and(y_true, y_pred))
	pred_positives = tf.reduce_sum(y_pred)
	
	return true_positives / pred_positives

# Funções
def load_image(path):
	image = Image.open(path)
	image = image.convert("RGB")
	image = tf.image.resize_with_crop_or_pad(image, 80,80)
	image = tf.image.resize(image, [height, width])
	return np.asarray(image)
	
def load_dataset(selection, seed=None, weight="T1T2"):
	# Obter a lista de imagens
	images = []
	labels = []
	
	for vertebra in selection:
		vertebra_data = image_base[vertebra]
		vertebra_class = vertebra_data["Class"]
		
		if weight == "T1T2" or weight == "T1":
			for path in vertebra_data["T1"]:
				images.append(path)
				labels.append(vertebra_class)
		
		if weight == "T1T2" or weight == "T2":
			for path in vertebra_data["T2"]:
				images.append(path)
				labels.append(vertebra_class)
	
	image_paths = np.array(images)
	images = np.array([load_image(x) for x in images]) / 255
	labels = np.array(labels).reshape(-1, 1)
	
	# Embaralhar os dados
	indices = np.arange(images.shape[0])
	if seed != None:
		np.random.seed(seed)
	np.random.shuffle(indices)
	
	image_paths = image_paths[indices]
	images = images[indices]
	labels = labels[indices]
	
	return image_paths, images, labels

def load_from_file():
	# Abrir o arquivo de partição
	df = pd.read_csv("72.csv")
	
	# Obter os dados
	images = df["Image"].values
	labels = df["Class"].values
	
	# Separar as imagens de treino e de teste
	idx_train = df.index[df["Train"] == 1]
	idx_test = df.index[df["Test"] == 1]
	
	X_train, X_test = images[idx_train], images[idx_test]
	y_train, y_test = labels[idx_train], labels[idx_test]
	

def create_model():
	# Obter o modelo base
	model_name = "ResNet152V2"
	base_model = keras.applications.ResNet152V2(include_top=False, input_shape=(height, width, channels), weights='imagenet')
	
	# Congelar as camadas da rede
	num_layers = int(freeze * len(base_model.layers))
	for i in range(num_layers):
		base_model.layers[i].trainable = False
	
	# Construir o modelo
	model = keras.models.Sequential([
		base_model,
		keras.layers.GlobalAveragePooling2D(),
		keras.layers.Dense(dense, activation='relu'),
		keras.layers.BatchNormalization(),
		keras.layers.Flatten(),
		keras.layers.Dropout(dropout),
		keras.layers.Dense(1, activation='sigmoid')
	])
	
	model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9), loss=keras.losses.BinaryCrossentropy(), metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5), keras.metrics.AUC(name="auc", curve="ROC"), test_accuracy, f1_score, specificity, sensitivity, precision])
	
	return model, model_name

# Criar a pasta de checkpoint e de output caso elas não existam
if not os.path.isdir(checkpoint_folder):
	os.makedirs(checkpoint_folder)

if not os.path.isdir(output_folder):
	os.makedirs(output_folder)

# Validação cruzada
kf = KFold(n_splits=k)

for fold, (train, val) in enumerate(kf.split(vertebral_bodies)):
	# Separar os dados
	selection_train, selection_val = vertebral_bodies[train], vertebral_bodies[val]
	train_image_paths, X_train, y_train = load_dataset(selection_train)
	val_image_paths, X_val, y_val = load_dataset(selection_val)
	
	# Treinar o modelo
	model, model_name = create_model()
	checkpoint_filepath = f"{checkpoint_folder}/{model_name}_fold_{fold}.keras"
	checkpoint = keras.callbacks.ModelCheckpoint(filepath=checkpoint_filepath, monitor="val_accuracy", mode="max", save_best_only=True)
	early = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, mode='max')
	lr_reduce = keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.1, min_delta=1e-5, patience=3, verbose=0)
	
	with tf.device('/device:GPU:0'):
		history = model.fit(
			X_train,
			y_train,
			steps_per_epoch=len(X_train) // batch_size,
			validation_steps=len(X_val) // batch_size,
			batch_size=batch_size,
			epochs=epochs,
			validation_data=(X_val, y_val),
			callbacks=[checkpoint, early, lr_reduce]
		)
	
	# Carregar o modelo e fazer a previsão
	model = keras.models.load_model(checkpoint_filepath, custom_objects={"test_accuracy": test_accuracy, "f1_score": f1_score, "specificity": specificity, "sensitivity": sensitivity, "precision": precision})
	y_pred = model.predict(X_val)
	
	df_filepath = f"{output_folder}/prediction_fold_{fold}.csv"
	df_pred = pd.DataFrame({
		"Image": val_image_paths,
		"Class": y_val.flatten(),
		"Prediction": y_pred.flatten(),
		"PredictedClass": (y_pred > 0.5).astype(int).flatten()
	})
	
	# Salvar as previsões do modelo	
	df_pred.to_csv(df_filepath, index=False)
	
	# Calcular as métricas
	y_true_tf = tf.constant(y_val)
	y_pred_tf = tf.constant(y_pred)
	
	model_metrics = {}
	
	# AUC
	auc = keras.metrics.AUC(name="auc", curve="ROC")
	auc.update_state(y_true_tf, y_pred_tf)
	model_metrics["auc"] = auc.result().numpy()
	
	# Acurácia
	acc = keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5)
	acc.update_state(y_true_tf, y_pred_tf)
	model_metrics["accuracy"] = acc.result().numpy()
	
	# Precisão
	model_metrics["precision"] = precision(y_true_tf, y_pred_tf)
	
	# Sensibilidade
	model_metrics["sensitivity"] = sensitivity(y_true_tf, y_pred_tf)
	
	# Especificidade
	model_metrics["specificity"] = specificity(y_true_tf, y_pred_tf)
	
	# Medida F1
	model_metrics["f1_score"] = f1_score(y_true_tf, y_pred_tf)
	
	# Converter as métricas para float
	for key, value in model_metrics.items():
		model_metrics[key] = float(value)
	
	# Salvar as métricas do modelo
	metrics_filepath = f"{output_folder}/metrics_fold_{fold}.json"
	
	file = open(metrics_filepath, "w", encoding="utf-8")
	file.write(json.dumps(model_metrics, indent="\t", ensure_ascii=False))
	file.close()