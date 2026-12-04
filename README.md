# FolhaS: classificação de doenças em folhas

Aplicação web do projeto de Inteligência Computacional (ISEC, 2026/27), Fase III.

**Aplicação online:** COLOCAR_AQUI_O_LINK_DO_STREAMLIT

## O que faz

- Recebe uma ou várias imagens (ficheiro ou câmara)
- Mostra a imagem submetida e a versão 64x64 que o modelo recebe
- Apresenta a classe prevista, a confiança, as 5 classes mais prováveis e as probabilidades das 38 classes
- Mantém um histórico das imagens classificadas na sessão

## Modelo

- Base: MobileNetV2 pré-treinada no ImageNet (congelada), entrada 64x64 redimensionada para 96x96
- Topo: Dense(512, ReLU) + Dropout(0.52) + Dense(38, softmax), otimizado com PSO, GWO, Random Search e Grid Search
- Treino: PlantVillage (versão a cores), conjunto de treino balanceado
- Teste (PlantVillage): accuracy 0.947, F1 macro 0.934

## Pré-processamento (igual ao do treino)

1. Rodar segundo o EXIF e converter para RGB
2. Recortar o quadrado central
3. Redimensionar para 256x256 (bilinear) e depois para 64x64 (nearest)
4. Dividir por 255

## Ficheiros

- `app.py`: aplicação Streamlit
- `modelo/modelo_final_sem_aug.keras`: modelo treinado
- `modelo/classes.json`: nomes das 38 classes pela ordem das saídas do modelo
- `requirements.txt`: dependências

## Correr localmente

```
pip install -r requirements.txt
streamlit run app.py
```

## Limitações

O modelo foi treinado apenas com fotografias de laboratório (PlantVillage). Com fotografias reais o desempenho é muito inferior (accuracy de 13.6% no conjunto de teste do PlantDoc). Ver o relatório.

## Dados

- PlantVillage: Hughes, D. P. e Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.
- PlantDoc (usado só para avaliação): Singh, D. et al. (2020). PlantDoc: A Dataset for Visual Plant Disease Detection. CoDS-COMAD 2020. Licença CC BY 4.0.
