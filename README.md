# 🤖 Tokenizadores Automáticos - Comparador de Tokenización

Un sistema completo para comparar diferentes métodos de tokenización con **cálculo automático de parámetros** y validación de requisitos mínimos.

## 🚀 Características

- **6 Tokenizadores diferentes** con parámetros automáticos
- **Validación inteligente** de requisitos mínimos
- **Cálculo automático** de vocab_size y parámetros
- **Análisis de compatibilidad** por tipo de texto
- **Interfaz de línea de comandos** fácil de usar
- **Manejo inteligente de errores** y recomendaciones

## 📦 Tokenizadores Incluidos

| Tokenizador | Descripción | Parámetros Automáticos |
|-------------|-------------|----------------------|
| **BPE Auto** | Byte-Pair Encoding (Hugging Face) | ✅ vocab_size, min_frequency |
| **SentencePiece Auto** | Google SentencePiece | ✅ vocab_size, character_coverage |
| **ByteLevel Auto** | GPT-style tokenización | ✅ vocab_size para bytes |
| **WordPiece Auto** | BERT-style WordPiece | ✅ vocab_size automático |
| **TikToken** | OpenAI GPT tokenizador | ✅ Pre-entrenado |
| **Hybrid Auto** | Estrategia inteligente adaptativa | ✅ Selección automática |

## 📋 Requisitos del Sistema

- Python 3.7+
- Windows/Linux/macOS
- 4GB RAM mínimo (recomendado 8GB)

## 🛠️ Instalación

### Opción 1: Instalación automática
```bash
pip install -r requirements.txt
```

### Opción 2: Instalación manual
```bash
pip install tokenizers transformers sentencepiece tiktoken
```

### Opción 3: Instalación mínima (solo esenciales)
```bash
pip install tokenizers>=0.15.0 transformers>=4.30.0
```

## 🎯 Uso Básico

### 1. Ejecutar con texto por defecto
```bash
python tokenex_auto.py
```

### 2. Usar tu propio archivo de texto
```bash
python tokenex_auto.py --archivo mi_texto.txt
```

### 3. Mostrar todos los tokens generados
```bash
python tokenex_auto.py --archivo mi_texto.txt --mostrar-tokens
```

### 4. Ayuda completa
```bash
python tokenex_auto.py --help
```

## 📊 Ejemplo de Salida

```
🔍 VALIDACIÓN DE REQUISITOS MÍNIMOS:
--------------------------------------------------
📊 Tu texto tiene:
   • 303 caracteres
   • 45 palabras
   • 38 palabras únicas
   • 52 caracteres únicos

✅ COMPATIBILIDAD POR TOKENIZADOR:
--------------------------------------------------
✅ BPE Auto (Hugging Face)
✅ SentencePiece Auto
✅ ByteLevel Auto
✅ WordPiece Auto
✅ TikToken (OpenAI)
✅ Hybrid Auto

```

## ⚠️ Requisitos Mínimos por Tokenizador

| Tokenizador | Caracteres | Palabras | Palabras Únicas | Caracteres Únicos |
|-------------|------------|----------|----------------|------------------|
| SentencePiece Auto | 100+ | 15+ | 7+ | 20+ |
| WordPiece Auto | 100+ | 15+ | 7+ | 20+ |
| BPE Auto | 50+ | 10+ | 5+ | 15+ |
| ByteLevel Auto | 30+ | 5+ | 3+ | 10+ |
| Hybrid Auto | 20+ | 3+ | 2+ | 8+ |
| TikToken | 1+ | 1+ | 1+ | 1+ |

## 🧠 Cálculo Automático de Parámetros

### SentencePiece Auto
- **vocab_size**: Basado en longitud del texto y diversidad de caracteres
- **character_coverage**: 0.98-0.9999 según diversidad del texto
- **model_type**: unigram (optimizado para eficiencia)

### BPE Auto
- **vocab_size**: 1.5x palabras únicas + margen de seguridad
- **min_frequency**: Ajustado automáticamente según tamaño del texto

### WordPiece Auto
- **vocab_size**: 2x palabras únicas (max 30,000)
- **continuing_subword_prefix**: "##" (estándar BERT)

### ByteLevel Auto
- **vocab_size**: 2x bytes únicos (min 256, max 2000)
- **add_prefix_space**: false (optimizado para español)

## 🔧 Archivos de Prueba Incluidos

El proyecto incluye archivos de prueba para diferentes escenarios:

- `texto_pequeno.txt` - 34 caracteres (prueba límites mínimos)
- `texto_mediano.txt` - 76 caracteres (prueba compatibilidad)
- `texto_completo.txt` - 303 caracteres (funciona con todos)

## 🐛 Solución de Problemas

### Error: "Vocabulary size too high"
```bash
# El sistema automático ya calcula el tamaño óptimo
# Si persiste, usar texto más largo o diverso
```

### Error: "Character coverage must be between 0.98 and 1.0"
```bash
# El sistema ajusta automáticamente según diversidad del texto
# Verificar que el texto tenga suficientes caracteres únicos
```

### Tokenizador incompatible
```bash
# El sistema muestra automáticamente qué falta:
⚠️  Faltan: 15 palabras, 5 caracteres únicos
```

## 📚 Casos de Uso

### 1. Análisis de Eficiencia
Comparar qué tokenizador genera menos tokens para tu tipo de texto:
```bash
python tokenex_auto.py --archivo documento_tecnico.txt
```

### 2. Validación de Requisitos
Verificar si tu texto es suficiente para entrenar tokenizadores:
```bash
python tokenex_auto.py --archivo texto_minimo.txt
```

### 3. Desarrollo de Modelos
Elegir el mejor tokenizador para tu modelo de lenguaje:
```bash
python tokenex_auto.py --archivo corpus_entrenamiento.txt --mostrar-tokens
```

## 🎯 Recomendaciones de Uso

### Para textos cortos (< 100 caracteres)
- Usar **TikToken** (pre-entrenado)
- O **Hybrid Auto** (adaptativo)

### Para textos medianos (100-1000 caracteres)
- **SentencePiece Auto** para múltiples idiomas
- **BPE Auto** para inglés técnico

### Para textos largos (> 1000 caracteres)
- **WordPiece Auto** para máxima eficiencia
- **ByteLevel Auto** para caracteres especiales

## 🤝 Contribución

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. Commit tus cambios (`git commit -am 'Agregar nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Crea un Pull Request

## 📄 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para detalles.

## 🙏 Agradecimientos

- **Hugging Face** por la librería tokenizers
- **Google** por SentencePiece
- **OpenAI** por TikToken
- **Microsoft** por la investigación en WordPiece

## 📞 Contacto

Si tienes preguntas o sugerencias:
- 📧 Email: tu-email@ejemplo.com
- 🐛 Issues: [GitHub Issues](https://github.com/derpmagician/tokenizadores-auto/issues)
- 📖 Documentación: [Wiki del proyecto](https://github.com/derpmagician/tokenizadores-auto/wiki)

---
⭐ **¡Si este proyecto te ayudó, dale una estrella!** ⭐
