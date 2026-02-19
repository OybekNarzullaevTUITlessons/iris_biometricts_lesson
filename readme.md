# Biomerik tizimlar

## IRIS biometrik tizimlari

Ushbu amaliy ishda inson ko'zi shox partasi asosida insonni tanib olish dasturi ishlab chiqilgan

## Dasturni ishga tushirish

#### 1. Pythonni o'rnatish

Tavsiya etiladigan versiya 3.13.3
Pythonni yuklab olish uchun havola https://www.python.org/downloads/

#### 2. Virtual environmentni sozlash

```shell
python -m venv venv
./venv/Scripts/activate
```

#### 3. Kerakli paketlarni o'rnatish

```shell
pip install -r requirements.txt
```

#### 4. Datasetni yig'ish

```shell
python collect_iris.py --user <ismingiz>
```

#### 5. Xususiyatlar vektorini shakllantirish

```shell
python extract_features.py --user <ismingiz>
```

#### 6. Ishga tushirish

```shell
python verify_iris.py --user <ismingiz>
```
