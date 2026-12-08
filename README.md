<div align="center">

# AnnotateLab

**Ferramenta de anotação de antibiogramas** — discos de antibiótico e halos de inibição

*Django · OpenCV · sidecars JSON*

</div>

---

## Sumário

- [Visão geral](#visão-geral)
- [Instalação](#instalação)
- [Conceitos-chave](#conceitos-chave)
- [Fluxo de trabalho](#fluxo-de-trabalho)
- [Ferramentas do editor](#ferramentas-do-editor)
- [Atalhos de teclado](#atalhos-de-teclado)
- [Pré-anotação automática](#pré-anotação-automática)
- [Conjuntos de rótulos](#conjuntos-de-rótulos)
- [Exportações](#exportações)
- [Segmentação de discos](#segmentação-de-discos)
- [Formato do sidecar](#formato-do-sidecar)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Referências](#referências)

---

## Visão geral

O AnnotateLab é uma aplicação web local (Django) para anotar imagens de
antibiogramas — placas de Petri com discos de antibiótico e seus halos de
inibição — com dois objetivos de dataset em mente:

| Dataset | Alimentado por | Uso pretendido |
|---|---|---|
| **Classificador de discos** | recortes rotulados por sigla de antibiótico | treinar um modelo que reconhece qual antibiótico está em cada disco |
| **Segmentação de halos** | máscaras binárias do rótulo reservado `halo` | treinar um modelo que delimita a zona de inibição |

Você vincula uma pasta de imagens no seu computador, navega por elas uma a
uma (ou aos milhares, com paginação em janelas), desenha ou pré-anota as
regiões, e as anotações são salvas automaticamente — sem precisar apertar
nada.

---

## Instalação

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Acesse **http://127.0.0.1:8000**

---

## Conceitos-chave

> Estes três pontos resumem as decisões de arquitetura do projeto — o
> raciocínio completo está em [`docs/adr/0001-annotation-tool-design.md`](docs/adr/0001-annotation-tool-design.md).

**1. A pasta é a fonte da verdade, não o banco.**
Cada projeto aponta para uma pasta (`source_dir`) no seu disco. As imagens
são lidas **no lugar** — nunca copiadas. Anotar uma imagem `plate01.png`
grava um sidecar `plate01.json` bem ao lado dela. O banco de dados (SQLite)
guarda só um índice leve: quais projetos existem, quais imagens cada um tem,
a paleta de rótulos e os conjuntos salvos.

**2. Dois vocabulários de rótulo independentes.**
O rótulo reservado **`halo`** marca uma zona de inibição (classe única, usada
para segmentação). Qualquer outro rótulo — `AMP`, `GEN`, `CIP`, etc. — é a
sigla de um antibiótico em um disco (classe multiclasse, usada para o
classificador). Não há vínculo entre um halo e o disco que o causou; são dois
pipelines de treino separados.

**3. Salva sozinho, sempre.**
Cada edição (desenhar, mover, redimensionar, clonar, apagar, re-rotular)
agenda um salvamento automático ~1s depois de você parar de mexer. Trocar de
imagem também salva a atual antes de carregar a próxima. Você pode fechar a
aplicação a qualquer momento sem se preocupar em salvar manualmente
(`Ctrl+S` continua disponível como reforço).

---

## Fluxo de trabalho

```
1. Vincular pasta          →  informe o caminho no painel esquerdo
2. Pré-anotar (opcional)   →  contorno + fitEllipse detecta discos/halos
3. Ajustar manualmente     →  mover, redimensionar, rotular, clonar
4. Navegar                 →  setas ←/→, miniaturas, ou digitar o nº da imagem
5. Exportar                →  recortes (classificador) e/ou máscaras (segmentação)
```

Repita o ciclo pré-anotar → ajustar → exportar quantas vezes quiser — não
existe um número fixo de imagens que precisa anotar de uma vez. Anote um
lote, treine, avalie, e volte para anotar mais se a acurácia não for
suficiente.

---

## Ferramentas do editor

| Ferramenta | Atalho | O que faz |
|---|:---:|---|
| **BBOX** | `R` | desenha um retângulo alinhado aos eixos |
| **ELIPSE** | `E` | desenha uma elipse (arraste livre — não é restrita a círculo) |
| **POLÍGONO** | `P` | clique para adicionar vértices; `Enter` ou duplo-clique fecha |
| **AJUSTAR** | `S` | clique numa região para mover/redimensionar (alças); clique fora **arrasta a tela** (pan) |
| **CLONAR** | `C` | clique num pixel → copia a anotação mais próxima, recentralizada ali (bom para carimbar discos repetidos) |
| **DISCO** | `D` | clique em um disco → `HoughCircles` num recorte em volta do clique cria o círculo |

**Zoom e navegação da tela**
- Roda do mouse: zoom **ancorado no cursor** (o ponto sob o mouse não se move).
- Ferramenta AJUSTAR, clique fora de qualquer região: arrasta a tela (pan).
- Segurar **Espaço**: pan temporário em qualquer ferramenta, mesmo em cima de uma região.
- Botão do meio do mouse: pan, sempre.

**Ir direto para uma imagem**
Um campo numérico ao lado da barra de progresso funciona como em um leitor
de PDF: digite o número da imagem e aperte `Enter` para saltar até ela.

---

## Atalhos de teclado

| Tecla | Ação |
|---|---|
| `←` `→` | imagem anterior / seguinte (salva a atual antes de trocar) |
| `R` `E` `P` `S` `C` | trocar de ferramenta (veja a tabela acima) |
| `Espaço` (segurar) | pan temporário |
| `Enter` | fechar o polígono em desenho |
| `Delete` | apagar a anotação selecionada |
| `Esc` | cancelar desenho / fechar modais |
| `+` `-` | zoom in / out |
| `Ctrl+S` | forçar salvamento imediato |

---

## Pré-anotação automática

O botão **Pré-anotar** detecta regiões automaticamente por **contorno +
`cv2.fitEllipse`** — o mesmo algoritmo para discos e halos, já que ambos são
aproximadamente elípticos. As detecções entram marcadas com fonte `auto`
(exibidas com contorno tracejado `⊙`) e podem ser ajustadas ou re-rotuladas
como qualquer anotação manual.

**Três métodos de detecção**, escolhidos no modal (**Discos** é o padrão e usa
só os raios; padrão 40–70 px, `0` = automático). Cada método abre com valores
iniciais calibrados em fotos de celular de 3072×4096:

| Método | Baseado em | Melhor para |
|---|---|---|
| **Discos** | `HoughCircles` + filtro de papel branco impresso | discos de antibiótico, em fotos onde a placa ocupa a maior parte do quadro |
| **Bordas** | `cv2.Canny` | halos — a zona de inibição tem um contorno de intensidade bem definido |
| **Limiar** | limiarização adaptativa | discos de **baixo contraste** — funciona pela região preenchida, não pela borda, então não depende de um gradiente forte |

**Filtros disponíveis:** raio mínimo/máximo, alongamento máximo (descarta
elipses muito esticadas — ruído/traços que não são nem disco nem halo), e
realce de contraste local (CLAHE) para cenas com iluminação irregular.

- **Escopo**: Todas / Imagem atual / **Intervalo** (ex: da imagem 20 até a 40).
- Rodar com escopo **Todas** pede confirmação antes de disparar, já que reprocessa o projeto inteiro.
- **Os parâmetros ficam salvos** por projeto (no navegador) — ajustar o slider uma vez e rodar não perde a configuração num refresh da página.

---

## Conjuntos de rótulos

Pensado para antibiogramas com **o mesmo layout físico de discos**, mas
raios de halo diferentes de imagem para imagem.

1. Anote (ou pré-anote + corrija) uma imagem de referência.
2. Em **Conjuntos**, salve — isso grava o rótulo **e a posição relativa**
   (fração da largura/altura) de cada região.
3. Aplique o conjunto a outra imagem: cada posição salva é atribuída à
   **região mais próxima** ali — por proximidade espacial, não pela ordem em
   que as regiões foram desenhadas ou detectadas.

Isso torna a aplicação robusta a pequenas diferenças de resolução entre
fotos e a mudanças na ordem de detecção (comum quando os raios variam). Se o
número de regiões detectadas for diferente do número de rótulos salvos, ele
aplica o que der (`min`) e sinaliza a diferença — o resto se corrige à mão.

- **Escopo**: Imagem atual / Todas / Intervalo (igual à pré-anotação).
- Aplicar com escopo **Todas** também pede confirmação antes de sobrescrever rótulos no projeto inteiro.

---

## Exportações

| Botão | Gera | Conteúdo |
|---|---|---|
| **Recortes (disks)** | ZIP | um recorte PNG por região do rótulo escolhido, em pastas por rótulo, + `manifest.csv` — pronto para treinar o classificador |
| **Máscaras (halo)** | ZIP | uma máscara binária PNG por imagem, com todas as regiões `halo` preenchidas — pronto para treinar segmentação |
| **Exportar JSON** | arquivo único | todos os sidecars do projeto agregados em um JSON |

Apenas imagens **efetivamente anotadas** entram nos recortes e nas máscaras
— imagens sem sidecar são ignoradas silenciosamente, não geram entradas
vazias. O Exportar JSON lista todas as imagens do projeto (as sem anotação
aparecem com `"regions": []`).

---

## Segmentação de discos

Quatro scripts em `scripts/` treinam e avaliam um U-Net que segmenta os discos
de antibiótico. Todos leem os sidecars direto das pastas — o banco não entra.

| Script | Faz |
|---|---|
| `export_disk_masks.py` | pastas do AnnotateLab → dataset imagem/máscara. `--layout group` preserva o grupo de origem |
| `train_segmentation.py` | treina deixando um grupo inteiro de fora (`--holdout`) e mede nele |
| `eval_holdout.py` | avalia um checkpoint numa pasta, em resolução nativa, com métrica por disco |
| `stress_test.py` | perfil de robustez: F1 sob deslocamentos controlados de cor, exposição, foco, escala |

O **grupo** é o nome da pasta de origem (`B`, `TH_red`, ...) — na prática um
modelo de placa e um lote de aquisição. Ele é a unidade que importa: dividir
treino/validação por imagem sorteada mistura placas do mesmo lote dos dois
lados e a métrica passa a medir memorização do lote. Por isso o protocolo
padrão é deixar um grupo inteiro de fora.

```bash
# 1. dataset preservando o grupo (só pastas com anotação revisada)
python scripts/export_disk_masks.py .../B .../C_red .../NF_red .../TH_red out/ --layout group

# 2. treina sem ver TH_red
python scripts/train_segmentation.py out/ --holdout TH_red --checkpoint disk_seg_TH.pt

# 3. mede no grupo não visto, em resolução nativa
python scripts/eval_holdout.py disk_seg_TH.pt .../TH_red --overlays overlays/

# 4. perfil de robustez a deslocamento de domínio
python scripts/stress_test.py disk_seg_TH.pt .../TH_red --limit 80
```

Só entram pastas com anotação **revisada**. Uma pasta pré-anotada e ainda não
corrigida tem sidecar para toda imagem e passa despercebida no export — o sinal
é o rótulo: regiões ainda em `"label": "object"` e `"source": "auto"` em 100%
das regiões nunca foram tocadas por um humano.

---

## Formato do sidecar

Um arquivo `<nome-da-imagem>.json` por imagem, escrito na mesma pasta:

```json
{
  "schema": "annotatelab/1.0",
  "image": "plate01.png",
  "width": 500,
  "height": 500,
  "regions": [
    {
      "id": "r1",
      "geometry": "ellipse",
      "role": "disk",
      "label": "AMP",
      "source": "manual",
      "ellipse": { "cx": 180, "cy": 170, "rx": 16, "ry": 16, "angle": 0 }
    },
    {
      "id": "r2",
      "geometry": "polygon",
      "role": "halo",
      "label": "halo",
      "source": "auto",
      "polygon": { "points": [[120, 90], [260, 95], [255, 230], [118, 225]] }
    }
  ]
}
```

- `geometry` ∈ `ellipse | polygon | bbox` — um círculo é uma elipse com `rx == ry`.
- `role` é derivado do rótulo (`halo` → `"halo"`, qualquer outro → `"disk"`) e gravado explicitamente.
- `source` ∈ `manual | auto` — indica se veio da pré-anotação ou de desenho manual.

---

## Estrutura do projeto

```
annotator/
├── models.py      Project (source_dir) · ImageEntry (índice) · Tag · TagConfiguration
├── store.py       I/O dos sidecars JSON — a fonte da verdade
├── detect.py       pré-anotação: contorno + fitEllipse (bordas / limiar)
├── views.py        scan de pasta · serviço de imagem · save/load · detect ·
│                    conjuntos · exportações (recortes, máscaras, JSON)
├── urls.py         roteamento
└── templates/
    └── annotator/
        ├── index.html    lista de projetos
        └── editor.html   UI de anotação (canvas + ferramentas)
```

---

## Referências

- [`docs/adr/0001-annotation-tool-design.md`](docs/adr/0001-annotation-tool-design.md) — decisões de arquitetura e alternativas consideradas
- [`docs/adr/0002-disk-segmentation-training-protocol.md`](docs/adr/0002-disk-segmentation-training-protocol.md) — protocolo de treino e avaliação da segmentação de discos
- [`docs/glossary.md`](docs/glossary.md) — termos do domínio (antibiograma, halo, conjunto de rótulos, etc.)
