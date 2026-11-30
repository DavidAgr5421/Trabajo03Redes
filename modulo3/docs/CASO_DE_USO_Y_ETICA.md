# Caso de uso, ética y limitaciones

## Caso de uso

- Usuario: cliente interesado en turismo dentro de una plataforma de viajes.
- Momento: al explorar destinos o comenzar una reserva.
- Canal propuesto: plataforma web o aplicación móvil; no está implementado un
  componente de interfaz.
- K del producto: 10 destinos.
- K usado en experimentación: 5, 10 y 20.
- Información disponible: preferencias del usuario, tamaño del grupo y variables
  de destino como estado, tipo y época.
- Historial: interacciones anteriores disponibles al momento de inferencia.
- Usuario nuevo: usa popularidad o popularidad condicionada por perfil.
- Exclusión: se eliminan destinos presentes en entrenamiento y validación antes
  de construir el ranking experimental.

## Privacidad y datos

Los usuarios están identificados solo por IDs y atributos básicos. El proyecto
no debe añadirse un nombre o correo de uso publicitario sin consentimiento.
Los datos proceden del dataset
`Travel Recommendation Dataset`, publicado por Aman Mehra en Kaggle:
https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset.
La procedencia está documentada, pero el carácter real/sintético no debe
afirmarse a partir de patrones visuales sin una declaración explícita de la fuente.

## Sesgos y limitaciones

- El sesgo de popularidad puede concentrar rutas y limitar diversidad.
- Los pocos usuarios/destinos tienen distribuciones largas y hacen inestable la
  estimación.
- La métrica top-K no mide reservas o satisfacción reales.
- Los ratings >=4 son una definición operativa de positivo, no una prueba de
  conversión.
- Los datos no permiten calibrar probabilidades de compra.
- Las recomendaciones pueden generalizar mal fuera de India o fuera de la
  distribución histórica disponible.
- La simulación cold-start elimina historial para evaluación, pero no demuestra
  comportamiento con usuarios realmente desconocidos y sin perfil completo.
- Las recomendaciones potenciales no garantizan preferencia del cliente.
