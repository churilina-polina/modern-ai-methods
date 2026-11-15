"""Оформление отчета (стили, титульный лист, содержание) — общее с ЛР1."""
import json
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'task10', 'results.json')
REPO_URL = 'https://github.com/churilina-polina/modern-ai-methods/tree/main/lab02'

doc = Document()

# ---------- Базовые стили: Times New Roman 14, интервал 1.5, отступ 1.25 см, по ширине ----------
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin, sec.right_margin = Cm(3), Cm(1.5)
sec.top_margin, sec.bottom_margin = Cm(2), Cm(2)

normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(14)
normal.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
pf = normal.paragraph_format
pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
pf.first_line_indent = Cm(1.25)
pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
pf.space_before = pf.space_after = Pt(0)

for name, size in (('Heading 1', 14), ('Heading 2', 14)):
    st = doc.styles[name]
    st.font.name = 'Times New Roman'
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = None
    st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    st.element.rPr.rFonts.set(qn('w:ascii'), 'Times New Roman')
    st.element.rPr.rFonts.set(qn('w:hAnsi'), 'Times New Roman')
    st.element.rPr.rFonts.set(qn('w:cs'), 'Times New Roman')
    # шрифт темы (Calibri) перебивает явно заданный — убираем привязку к теме
    for attr in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        st.element.rPr.rFonts.attrib.pop(qn(attr), None)
    f = st.paragraph_format
    f.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    f.first_line_indent = Cm(1.25)
    f.alignment = WD_ALIGN_PARAGRAPH.LEFT
    f.space_before = Pt(12)
    f.space_after = Pt(12)
    f.keep_with_next = True


def p(text='', bold=False, italic=False, align=None, indent=True, size=None, space_after=None):
    par = doc.add_paragraph()
    if text:
        r = par.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
    if align is not None:
        par.alignment = align
    if not indent:
        par.paragraph_format.first_line_indent = Cm(0)
    if space_after is not None:
        par.paragraph_format.space_after = Pt(space_after)
    return par


def rich(parts):
    """Абзац из фрагментов: строки или (текст, 'b'/'i'/'c') — жирный/курсив/код."""
    par = doc.add_paragraph()
    for part in parts:
        if isinstance(part, str):
            par.add_run(part)
        else:
            t, fmt = part
            r = par.add_run(t)
            r.bold = 'b' in fmt
            r.italic = 'i' in fmt
    return par


def bullets(items):
    for it in items:
        par = doc.add_paragraph()
        par.paragraph_format.first_line_indent = Cm(0)
        par.paragraph_format.left_indent = Cm(1.25)
        par.paragraph_format.first_line_indent = Cm(-0.5)
        if isinstance(it, str):
            par.add_run('– ' + it)
        else:
            par.add_run('– ')
            for part in it:
                if isinstance(part, str):
                    par.add_run(part)
                else:
                    r = par.add_run(part[0])
                    r.bold = 'b' in part[1]


def numbered(items):
    for i, it in enumerate(items, 1):
        par = doc.add_paragraph(f'{i}) {it}')
        par.paragraph_format.first_line_indent = Cm(0)
        par.paragraph_format.left_indent = Cm(1.25)
        par.paragraph_format.first_line_indent = Cm(-0.6)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def h1(text, center=False):
    par = doc.add_heading(text, level=1)
    if center:
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.first_line_indent = Cm(0)
    return par


def h2(text):
    return doc.add_heading(text, level=2)


fig_no = [0]
tab_no = [0]


def figure(placeholder, caption):
    """Место под скриншот + подпись «Рисунок N — ...» по центру."""
    fig_no[0] += 1
    par = p(align=WD_ALIGN_PARAGRAPH.CENTER, indent=False)
    par.paragraph_format.space_before = Pt(6)
    par.paragraph_format.keep_with_next = True
    img = os.path.join(HERE, 'img', f'fig{fig_no[0]:02d}.png')
    if os.path.exists(img):
        from PIL import Image
        w, h = Image.open(img).size
        width = min(16.0, 20.0 * w / h)          # не шире текста и не выше 20 см
        par.add_run().add_picture(img, width=Cm(width))
        par.paragraph_format.line_spacing = 1.0
    else:
        r = par.add_run(f'[ВСТАВИТЬ СКРИНШОТ: {placeholder}]')
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        r.italic = True
    cap = p(f'Рисунок {fig_no[0]} — {caption}', align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, space_after=6)
    return fig_no[0]


def table(caption, header, rows, widths=None):
    tab_no[0] += 1
    cap = p(f'Таблица {tab_no[0]} — {caption}', indent=False)
    cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cap.paragraph_format.keep_with_next = True
    cap.paragraph_format.space_before = Pt(6)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ''
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            if widths:
                cell.width = Cm(widths[i])
            for par in cell.paragraphs:
                par.paragraph_format.first_line_indent = Cm(0)
                par.paragraph_format.line_spacing = 1.0
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
                for r in par.runs:
                    r.font.size = Pt(14)
    # Таблица не разрывается между страницами
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement('w:cantSplit'); trPr.append(cs)
        if ri < len(t.rows) - 1:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return tab_no[0]


def add_field(par, instr):
    r = par.add_run()
    f1 = OxmlElement('w:fldChar'); f1.set(qn('w:fldCharType'), 'begin')
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = instr
    f2 = OxmlElement('w:fldChar'); f2.set(qn('w:fldCharType'), 'separate')
    t = OxmlElement('w:t'); t.text = 'Нажмите правой кнопкой → «Обновить поле», чтобы собрать содержание'
    f3 = OxmlElement('w:fldChar'); f3.set(qn('w:fldCharType'), 'end')
    r._r.append(f1); r._r.append(it); r._r.append(f2); r._r.append(t); r._r.append(f3)


# ======================================= ТИТУЛЬНЫЙ ЛИСТ =======================================
def tp(text, bold=False, size=14, space_after=0, align=WD_ALIGN_PARAGRAPH.CENTER):
    par = p(text, bold=bold, align=align, indent=False, size=size, space_after=space_after)
    par.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    return par


tp('Министерство науки и высшего образования Российской Федерации')
tp('федеральное государственное автономное образовательное учреждение высшего образования')
tp('«НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ ИТМО»', bold=True, space_after=24)
tp('Факультет прикладной информатики', space_after=40)

tp('ОТЧЕТ', bold=True)
tp('ПО ЛАБОРАТОРНОЙ РАБОТЕ № 2', bold=True, space_after=12)
tp('по дисциплине «Современные методы искусственного интеллекта»', space_after=12)
tp('Тема: «Решение задач NLP с помощью библиотеки Hugging Face»', space_after=40)

for line in ('Выполнила:', 'студентка группы K3320', 'Чурилина Полина Олеговна', '',
             'Проверил:', 'Царёв Д.В.'):
    par = tp(line, align=WD_ALIGN_PARAGRAPH.LEFT)
    par.paragraph_format.left_indent = Cm(9.5)


# Нумерация страниц — со второй страницы (титульный лист считается, но номер не ставится)
sec.different_first_page_header_footer = True
# «Санкт-Петербург 2026» — в нижнем колонтитуле титульного листа, чтобы всегда стоять внизу страницы
ffp = sec.first_page_footer.paragraphs[0]
for i, line in enumerate(('Санкт-Петербург', '2026')):
    par = ffp if i == 0 else sec.first_page_footer.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.first_line_indent = Cm(0)
    par.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    rr = par.add_run(line); rr.font.size = Pt(14); rr.font.name = 'Times New Roman'
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.paragraph_format.first_line_indent = Cm(0)
r = fp.add_run()
for tag, val in (('begin', None), ('instr', 'PAGE'), ('end', None)):
    if tag == 'instr':
        el = OxmlElement('w:instrText'); el.set(qn('xml:space'), 'preserve'); el.text = val
    else:
        el = OxmlElement('w:fldChar'); el.set(qn('w:fldCharType'), tag)
    r._r.append(el)
r.font.size = Pt(14)

page_break()

# ========================================= СОДЕРЖАНИЕ =========================================
tp('СОДЕРЖАНИЕ', bold=True, space_after=12)
toc = p(indent=False)
add_field(toc, 'TOC \\o "1-2" \\h \\z \\u')
page_break()


# ========================================== ВВЕДЕНИЕ ==========================================
h1('ВВЕДЕНИЕ', center=True)
rich([('Цель работы: ', 'b'),
      'получить практические навыки работы с методами обработки естественного языка (NLP): от классических '
      'приемов предобработки текста и статистических моделей до современных архитектур трансформеров '
      'из библиотеки Hugging Face.'])
p('Задачи работы:')
numbered([
    'выполнить токенизацию текста тремя токенизаторами NLTK и сравнить их;',
    'привести слова к корневой форме тремя стеммерами и проанализировать результат;',
    'лемматизировать те же слова в режимах «существительное» и «глагол»;',
    'разбить текст корпуса Brown на чанки;',
    'построить терм-документную матрицу модели Bag of Words и проанализировать ее;',
    'построить прогнозатор категорий текста на основе TF-IDF и мультиномиального байесовского классификатора;',
    'построить анализатор грамматического рода имени и подобрать оптимальное число последних букв N;',
    'построить сентимент-анализатор отзывов о фильмах;',
    'выполнить тематическое моделирование методом латентного размещения Дирихле (LDA);',
    'дообучить модель семейства BERT для задачи NLP с помощью библиотеки Hugging Face, оценить ее '
    'метрики Accuracy и F1 и проанализировать результаты инференса.',
])
rich([('Инструменты: ', 'b'),
      'Python 3.12, NLTK 3.10, scikit-learn 1.9, gensim 4.4, PyTorch 2.15, Hugging Face transformers 5.23 '
      'и datasets 5.2. Исходный код всех задач размещен в репозитории: ', REPO_URL, '.'])
rich(['Примечание. Код из методических указаний адаптирован под актуальные версии библиотек и '
      'исправлен: в задании 6 тестовые предложения преобразуются тем же векторизатором, что и обучающие '
      '(метод ', ('transform', 'c'), ' вместо ', ('fit_transform', 'c'),
      ', иначе словари обучающих и тестовых данных не совпадут и классификатор не сможет их обработать).'])
page_break()


# ================================ ЗАДАНИЕ 1 ================================
h1('1 Токенизация текстовых данных')
rich(['Программа ', ('task1_tokenization.py', 'c'), '. В качестве входного текста (п. 1.2) выбран фрагмент, '
      'содержащий сокращения, апострофы, дефис, время, денежную сумму и разные знаки препинания, чтобы '
      'различия токенизаторов были хорошо видны:'])
p('«Dr. Smith didn\'t expect the U.S. results so soon! The e-mail arrived at 9:30 a.m., and it cost only '
  '$3.50 to send. Isn\'t NLP amazing? Let\'s tokenize it.»', italic=True)
p('Результат токенизации тремя токенизаторами (п. 1.3) приведен на рисунке 1, сравнение на характерных '
  'фрагментах текста — в таблице 1.')
figure('терминальный вывод python task1_tokenization.py', 'Результаты трех токенизаторов NLTK')
table('Сравнение токенизаторов на характерных фрагментах текста',
      ['Фрагмент', 'word_tokenize', 'WordPunctTokenizer'],
      [["didn't", "did | n't", "didn | ' | t"],
       ['U.S.', 'U.S.', 'U | . | S | .'],
       ['e-mail', 'e-mail', 'e | - | mail'],
       ['9:30', '9:30', '9 | : | 30'],
       ['$3.50', '$ | 3.50', '$ | 3 | . | 50'],
       ['a.m.,', 'a.m. | ,', 'a | . | m | .,'],
       ['Всего токенов', '37', '52']], widths=[4, 5.5, 6])
rich([('Анализ (п. 1.4). ', 'b')])
bullets([
    [('sent_tokenize', 'b'), ' разбил текст на 4 предложения и правильно не стал резать текст на точках '
     'в сокращениях «Dr.», «U.S.», «a.m.»: модель Punkt обучена распознавать сокращения и отличать их '
     'от конца предложения.'],
    [('word_tokenize', 'b'), ' (Treebank-токенизатор) учитывает правила английского языка: сохраняет '
     'сокращения «U.S.», «a.m.», числа «9:30», «3.50» и слово «e-mail» целыми, отделяет знаки препинания и '
     'символ «$», а сокращенные формы делит лингвистически осмысленно: «didn\'t» → «did» + «n\'t», '
     '«Let\'s» → «Let» + «\'s». Это лучший вариант для дальнейшего анализа смысла.'],
    [('WordPunctTokenizer', 'b'), ' работает по простому регулярному выражению: последовательности букв и '
     'цифр — один токен, последовательности знаков препинания — другой. Поэтому он разрывает '
     'сокращения («U», «.», «S», «.»), слова с апострофом («didn», «\'», «t»), числа и время, а знаки «.,» '
     'склеивает в один токен. Токенов получилось 52 против 37, и многие из них не несут смысла. '
     'Зато он быстрый, предсказуемый и не зависит от языка.'],
])
p('Вывод: выбор токенизатора зависит от задачи. Для английского текста, где важен смысл, лучше '
  'word_tokenize; WordPunctTokenizer подходит для грубой и быстрой обработки или текстов на других '
  'языках; sent_tokenize нужен, когда единицей анализа является предложение.')

# ================================ ЗАДАНИЕ 2 ================================
h1('2 Стемминг')
rich(['Программа ', ('task2_stemming.py', 'c'), '. Набор входных слов (п. 2.2): writing, calves, be, '
      'branded, horse, randomize, possibly, provision, hospital, kept, scratchy, code, singing, studies, '
      'happiness, generously. Корневые формы, полученные стеммерами Porter, Lancaster и Snowball (п. 2.3), '
      'приведены на рисунке 2.'])
figure('терминальный вывод python task2_stemming.py', 'Результаты стемминга тремя стеммерами')
rich([('Анализ (п. 2.4). ', 'b'),
      'Стемминг отсекает окончания по эвристическим правилам, не проверяя, получилось ли настоящее слово. '
      'Поэтому большинство основ не являются словами: «calv», «hors», «hospit», «possibl», «happi», '
      '«studi». Слово «kept» не изменилось ни одним стеммером: неправильные формы глаголов правилами '
      'отсечения окончаний не обрабатываются.'])
bullets([
    [('Porter', 'b'), ' — классический и наиболее мягкий алгоритм. Он корректно убирает типичные '
     'суффиксы («writing» → «write», «branded» → «brand», «singing» → «sing»), но часто заменяет '
     '«y» на «i» («scratchi», «happi», «studi»).'],
    [('Lancaster', 'b'), ' — самый агрессивный: он отрезает больше всего и иногда сливает разные по смыслу '
     'слова: «possibly» → «poss», «generously» → «gen», «provision» → «provid», «code» → «cod» (совпадает '
     'с рыбой «cod»). Зато в отдельных случаях дает более читаемый результат: «studies» → «study», '
     '«happiness» → «happy».'],
    [('Snowball', 'b'), ' (Porter2) — улучшенная версия Porter. Результаты почти совпадают с Porter, но '
     'точнее на некоторых словах: «generously» → «generous» вместо «gener».'],
])
p('Вывод: для большинства задач оптимален Snowball как компромисс между силой сокращения слов и '
  'сохранением смысла; Lancaster полезен, когда нужно максимально уменьшить словарь, но он ошибочно '
  'объединяет разные слова.')

# ================================ ЗАДАНИЕ 3 ================================
h1('3 Лемматизация')
rich(['Программа ', ('task3_lemmatization.py', 'c'), '. Использован тот же набор слов, что и в задании 2 '
      '(п. 3.2). Результаты лемматизации WordNetLemmatizer в режимах «существительное» (pos=\'n\') и '
      '«глагол» (pos=\'v\') (п. 3.3) приведены на рисунке 3, сравнение со стеммингом — в таблице 2.'])
figure('терминальный вывод python task3_lemmatization.py', 'Результаты лемматизации в двух режимах')
table('Сравнение стемминга и лемматизации на показательных словах',
      ['Слово', 'Snowball', 'Лемма (n)', 'Лемма (v)'],
      [['calves', 'calv', 'calf', 'calve'], ['kept', 'kept', 'kept', 'keep'],
       ['studies', 'studi', 'study', 'study'], ['writing', 'write', 'writing', 'write'],
       ['singing', 'sing', 'singing', 'sing'], ['hospital', 'hospit', 'hospital', 'hospital']],
      widths=[4, 4, 4, 4])
rich([('Анализ (п. 3.4). ', 'b'),
      'В отличие от стемминга, лемматизатор использует словарь WordNet и всегда возвращает настоящее слово '
      '(лемму): «calves» → «calf», «studies» → «study», «hospital» не искажается. Он также справляется с '
      'неправильными формами, которые стеммеры пропускают: «kept» → «keep» в режиме глагола.'])
p('Результат зависит от указанной части речи. В режиме существительного глагольные формы («writing», '
  '«singing», «branded», «kept») остаются без изменений, потому что в словаре это допустимые '
  'существительные или формы, не являющиеся множественным числом. В режиме глагола, наоборот, '
  '«writing» → «write», «branded» → «brand», а «calves» → «calve» (глагол «телиться») вместо «calf». '
  'Наречия и прилагательные («possibly», «scratchy», «generously», «happiness») в обоих режимах не '
  'меняются, так как не являются ни формами существительного, ни формами глагола.')
p('Вывод: лемматизация точнее стемминга и дает осмысленные слова, но медленнее и требует знать часть '
  'речи слова, поэтому на практике ее применяют вместе с POS-теггером.')

# ================================ ЗАДАНИЕ 4 ================================
h1('4 Разбиение текста на чанки')
rich(['Программа ', ('task4_chunking.py', 'c'), ' (функция разбиения вынесена в модуль ',
      ('text_chunker.py', 'c'), ' и используется также в задании 5). Из коллекции Brown прочитаны первые '
      'N = 12 000 слов (п. 4.2) и разбиты на чанки по M = 700 слов (п. 4.3). Получилось 18 чанков: 17 '
      'полных и последний из оставшихся 100 слов. Для каждого чанка выведены первые 50 символов (п. 4.4), '
      'результат приведен на рисунке 4.'])
figure('терминальный вывод python task4_chunking.py', 'Чанки текста из коллекции Brown')
p('Чанкинг используется, когда длинный текст нужно обработать по частям: например, каждый чанк '
  'рассматривается как отдельный документ при построении терм-документной матрицы (задание 5) или '
  'при подаче текста в модель с ограничением длины входа.')

# ================================ ЗАДАНИЕ 5 ================================
h1('5 Модель Bag of Words')
rich(['Программа ', ('task5_bag_of_words.py', 'c'), '. Из коллекции Brown прочитаны первые N = 5 400 слов '
      'и разбиты на 7 чанков по M = 800 слов, каждому чанку присвоен индекс (п. 5.2). Терм-документная '
      'матрица построена с помощью CountVectorizer (п. 5.3) и приведена на рисунке 5.'])
figure('терминальный вывод python task5_bag_of_words.py', 'Терм-документная матрица')
rich([('Анализ (п. 5.4). ', 'b'),
      'Матрица имеет размер 7 документов × 21 слово; на рисунке она транспонирована для удобства: строки '
      '— слова, столбцы — чанки, значение ячейки — сколько раз слово встретилось в чанке. Параметры '
      'min_df = 7 и max_df = 20 оставляют в словаре только слова, которые встречаются во всех семи чанках, '
      'иначе словарь содержал бы тысячи слов и матрица не поместилась бы на экран.'])
bullets([
    'Почти все слова в словаре — служебные (стоп-слова): «the» встречается 43–71 раз в каждом чанке, '
    '«of» — 20–35 раз, «and», «in», «to» — десятки раз. Они есть в любом тексте и почти ничего не говорят о '
    'его содержании.',
    'Содержательных слов немного: «county», «state», «said» — они отражают тематику корпуса (первые '
    'документы Brown — газетные новости о местной политике).',
    'Видны различия между чанками: например, «by» встречается 14 раз в Chunk-4 и 3–6 раз в остальных, '
    '«that» — от 1 до 13 раз. Именно такие различия частот позволяют отличать документы друг от друга.',
    'Матрица не учитывает порядок слов и грамматику: «мешок слов» хранит только счетчики.',
])
p('Вывод: «сырые» частоты переоценивают роль частых служебных слов. Эту проблему решает взвешивание '
  'TF-IDF (задание 6), которое понижает вес слов, встречающихся во всех документах.')

# ================================ ЗАДАНИЕ 6 ================================
h1('6 Прогнозатор категорий')
rich(['Программа ', ('task6_category_predictor.py', 'c'), '. Для обучения выбраны пять категорий набора '
      '20 Newsgroups (п. 6.2), ключи соответствуют именам категорий в scikit-learn (таблица 3).'])
table('Категории классификации',
      ['Ключ в scikit-learn', 'Категория'],
      [['misc.forsale', 'Sales (продажи)'], ['rec.motorcycles', 'Motorcycles (мотоциклы)'],
       ['rec.sport.baseball', 'Baseball (бейсбол)'], ['sci.crypt', 'Cryptography (криптография)'],
       ['sci.space', 'Space (космос)']], widths=[7, 7])
p('Обучающий набор содержит 2 968 документов, словарь CountVectorizer — 40 605 слов. Признаки '
  'взвешены TF-IDF, классификатор — мультиномиальный наивный Байес. Для тестирования вручную составлены '
  '7 предложений (п. 6.6), результаты классификации (п. 6.9) приведены на рисунке 6 и в таблице 4.')
figure('терминальный вывод python task6_category_predictor.py', 'Результаты прогнозатора категорий')
table('Предсказанные категории тестовых предложений',
      ['Тестовое предложение', 'Категория', 'p'],
      [['You need to be careful with cars when you are driving on slippery roads', 'Motorcycles', '0.49'],
       ['A lot of devices can be operated wirelessly', 'Cryptography', '0.40'],
       ['Players need to be careful when they are close to goal posts', 'Baseball', '0.33'],
       ['Political debates help us understand the perspectives of both sides', 'Cryptography', '0.34'],
       ['The astronauts saw the Moon and distant planets through the telescope', 'Space', '0.65'],
       ['I am selling my used laptop, the price is negotiable', 'Sales', '0.61'],
       ['The new cipher uses a public key to encrypt the message', 'Cryptography', '0.86']],
      widths=[10.5, 3.5, 1.5])
rich([('Анализ (п. 6.10). ', 'b'),
      'Предложения с явными тематическими словами классифицированы правильно и уверенно: «cipher», '
      '«public key», «encrypt» → Cryptography (0.86), «astronauts», «planets», «telescope» → Space (0.65), '
      '«selling», «price» → Sales (0.61). Предложение о вождении автомобиля разумно отнесено к '
      'Motorcycles: ближайшей к нему категории, где тоже обсуждается дорога и вождение.'])
p('Неоднозначные предложения получают низкую вероятность (0.33–0.40). Фраза про «goal posts» отнесена к '
  'бейсболу, хотя речь скорее о футболе: футбола среди категорий нет, а слова «players», «careful» '
  'характерны для спортивной категории. Предложение о политических дебатах отнесено к криптографии, '
  'потому что категории «политика» среди пяти нет: классификатор всегда выбирает одну из известных ему '
  'категорий, даже если текст ни к одной не подходит (p = 0.34 — почти равновероятный выбор). '
  '«Беспроводные устройства» отнесены к криптографии, так как в этой группе часто обсуждаются '
  'устройства связи и их защита.')
p('Вывод: TF-IDF + наивный Байес хорошо работает для текстов с характерной лексикой. Вероятность '
  'предсказания полезно использовать как меру уверенности: низкое значение сигнализирует, что текст не '
  'относится ни к одной из известных категорий.')

# ================================ ЗАДАНИЕ 7 ================================
h1('7 Анализатор грамматического рода')
rich(['Программа ', ('task7_gender_classifier.py', 'c'), '. Обучающие данные — корпус names из NLTK: '
      '7 944 имени (2 943 мужских и 5 001 женское), перемешанные с seed = 5 и разделенные 80/20 '
      '(6 355 для обучения, 1 589 для теста). Признак — последние N букв имени, N меняется от 1 до 5. '
      'Для финального тестирования вручную составлена выборка имен: Alexander, Danielle, David, Cheryl, '
      'Polina, Elena, Dmitry, Nikita, Sasha. Результаты приведены на рисунке 7 и в таблице 5.'])
figure('терминальный вывод python task7_gender_classifier.py', 'Точность и предсказания пола для N = 1…5')
table('Точность и предсказания для каждого N',
      ['N', 'Accuracy', 'Cheryl', 'Dmitry', 'Nikita', 'Остальные имена'],
      [['1', '74.70 %', 'male', 'female', 'female', 'верно'],
       ['2', '78.79 %', 'female', 'female', 'female', 'верно'],
       ['3', '77.22 %', 'female', 'male', 'female', 'верно'],
       ['4', '69.98 %', 'female', 'male', 'male', 'верно'],
       ['5', '64.63 %', 'female', 'male', 'male', 'верно']], widths=[1.2, 2.6, 2.2, 2.2, 2.2, 4])
rich([('Анализ (п. 7.7). ', 'b'),
      'Точность сначала растет, а потом падает. При N = 1 признак слишком грубый: по одной последней букве '
      'нельзя различить, например, «Cheryl» и мужские имена на «l». При N = 2 точность максимальна '
      '(78.79 %): окончания «ia», «na», «ne», «ra» надежно указывают на женское имя, «rd», «rk», «er» — на '
      'мужское. При N ≥ 4 признак становится почти уникальным для каждого имени: при N = 4 у 31 % тестовых '
      'имен окончание ни разу не встречалось в обучающей выборке, при N = 5 — уже у 60 % (при N = 2 — '
      'меньше 1 %). Для таких имен классификатору не на что опереться, и он угадывает по априорной '
      'вероятности (женских имен в корпусе больше), поэтому точность падает до 64.63 %.'])
p('Предсказания для тестовых имен подтверждают это. Имена Alexander, Danielle, David, Polina, Elena '
  'определены верно при любом N. «Dmitry» при N = 1–2 ошибочно считается женским: в корпусе на «y» '
  'заканчиваются 461 женское и 332 мужских имени, на «ry» — 47 женских и 45 мужских, и только при N ≥ 3 '
  'окончание «try» (одно мужское имя, ни одного женского) дает правильный ответ. «Cheryl», наоборот, '
  'при N = 1 считается мужским (на «l» 187 мужских и 179 женских имен), а при N ≥ 2 — верно женским '
  '(на «yl» 16 женских и 6 мужских). «Nikita» и «Sasha» — мужские русские имена с типично женскими для английского '
  'языка окончаниями «a», поэтому модель, обученная на английских именах, относит их к женским при '
  'малых N; это ограничение обучающих данных, а не метода.')
rich([('Оптимальное значение N = 2', 'b'), ' — оно дает наибольшую точность на тестовой выборке. N = 3 '
      'дает близкий результат (77.22 %) и лучше работает на необычных именах вроде «Dmitry», но в среднем '
      'чуть хуже.'])

# ================================ ЗАДАНИЕ 8 ================================
h1('8 Сентимент-анализатор')
rich(['Программа ', ('task8_sentiment.py', 'c'), '. Использован корпус movie_reviews: 1 000 '
      'положительных и 1 000 отрицательных рецензий. Признаки — наличие слова в отзыве '
      '(словарь {слово: True}). Данные разбиты 80/20: 1 600 отзывов для обучения, 400 для теста. '
      'Метрики (п. 8.5) приведены на рисунке 8 и в таблице 6, 20 наиболее информативных слов (п. 8.6) — '
      'на рисунке 8, предсказания '
      'для отзывов, составленных вручную (пп. 8.7–8.8), — на рисунке 9 и в таблице 7.'])
figure('терминальный вывод python task8_sentiment.py: метрики и 20 информативных слов',
       'Метрики сентимент-анализатора и наиболее информативные слова')
table('Метрики на тестовой выборке (400 отзывов)',
      ['Класс', 'Precision', 'Recall', 'F1'],
      [['Positive', '0.659', '0.975', '0.786'], ['Negative', '0.952', '0.495', '0.651'],
       ['Accuracy (общая)', '', '', '0.735']], widths=[5, 3, 3, 3])
figure('терминальный вывод python task8_sentiment.py: предсказания для отзывов',
       'Предсказанная тональность отзывов, составленных вручную')
table('Предсказания для тестовых отзывов',
      ['Отзыв', 'Тональность', 'P(pos)', 'Верно?'],
      [['The costumes in this movie were great', 'Positive', '0.59', 'да'],
       ['I think the story was terrible and the characters were very weak', 'Negative', '0.20', 'да'],
       ['People say that the director of the movie is amazing', 'Positive', '0.60', 'да'],
       ['This is such an idiotic movie. I will not recommend it to anyone.', 'Negative', '0.13', 'да'],
       ['A wonderful, moving film with outstanding performances', 'Positive', '0.98', 'да'],
       ['The plot was not bad at all', 'Negative', '0.27', 'нет']], widths=[9.5, 2.5, 1.7, 1.8])
rich([('Анализ (п. 8.9). ', 'b'),
      'Точность классификатора 73.5 %. Метрики показывают сильный перекос: у класса Positive высокий recall '
      '(0.975), но низкая precision (0.659), у Negative — наоборот (precision 0.952, recall 0.495). То есть '
      'модель почти все положительные отзывы находит, но и половину отрицательных тоже считает '
      'положительными. Причина в признаках: учитывается только наличие слова, а длинные рецензии содержат '
      'сотни слов обоих оттенков, и нейтральные слова перевешивают.'])
p('Среди 20 наиболее информативных слов есть явно оценочные: «outstanding», «astounding», «affecting», '
  '«fascination» (позитив) и «insulting», «ludicrous», «uninvolving», «idiotic», «illogical» (негатив). '
  'Но есть и случайные слова: имена «anna», «seagal», «mulan» и слова «animators», «annual». Они попали в топ, '
  'потому что встречаются в нескольких отзывах одного класса: например, фильмы со Стивеном Сигалом '
  'критики оценивали отрицательно. Показательно, что слово «hatred» («ненависть») модель считает '
  'признаком положительного отзыва (в 9 раз чаще встречается в положительных): оно описывает сюжет '
  'фильма, а не отношение рецензента. Это переобучение на особенностях конкретного корпуса.')
p('Отзывы с явными оценочными словами определены правильно и уверенно («wonderful… outstanding» — '
  '0.98, «idiotic» — 0.87 негатива). Отзывы с нейтральной лексикой («costumes… were great», «director… '
  'amazing») определены правильно, но с низкой уверенностью (0.59–0.60). Отзыв «The plot was not bad at '
  'all» классифицирован неверно: модель «мешка слов» не понимает отрицания и видит только слово «bad». '
  'Эту проблему решают модели, учитывающие контекст, — например, трансформер BERT из задания 10.')

# ================================ ЗАДАНИЕ 9 ================================
h1('9 Тематическое моделирование (LDA)')
rich(['Программа ', ('task9_topic_modeling.py', 'c'), '. Текст из файла lab02_data.txt (10 предложений: '
      '5 об истории и 5 о математике) токенизирован RegexpTokenizer, очищен от стоп-слов и стеммирован '
      'SnowballStemmer. По токенам построен словарь (78 слов) и терм-документная матрица, затем обучена '
      'модель LDA с числом тем num_topics = 2 и passes = 25. Пять представительных слов каждой темы с их '
      'вкладами (п. 9.5) приведены на рисунке 10 и в таблице 8.'])
figure('терминальный вывод python task9_topic_modeling.py', 'Темы, найденные LDA, и проверка стабильности')
table('Пять представительных слов каждой темы',
      ['Тема 0 (история)', 'Вклад', 'Тема 1 (математика)', 'Вклад'],
      [['empir', '3.97 %', 'mathemat', '4.26 %'], ['time', '2.84 %', 'call', '3.04 %'],
       ['peopl', '2.84 %', 'cultur', '1.83 %'], ['histor', '2.84 %', 'europ', '1.83 %'],
       ['expand', '2.84 %', 'structur', '1.83 %']], widths=[4.5, 2.5, 4.5, 2.5])
rich([('Анализ. ', 'b'),
      'Темы в целом соответствуют смыслу текста: тема 0 — историческая («empir», «histor», «peopl», '
      '«expand», «time»), тема 1 — математическая («mathemat», «call», «structur»). Однако в тему 1 '
      'попали и исторические слова «cultur», «europ». Слова — основы после стемминга («empir» = '
      'empire/empires, «mathemat» = mathematics/mathematicians), поэтому выглядят «обрезанными». Вклады '
      'малы (2–4 %): тема — это распределение по всем 78 словам словаря, и ни одно слово не доминирует.'])
p('По предложениям модель разделила текст на 8 из 10 правильно: предложение 2 (алгебраические структуры) '
  'попало в историческую тему, а 3 (Ренессанс) — в математическую. Чтобы проверить надежность, модель '
  'была обучена с 12 разными начальными состояниями random_state: правильно группируется от 5 до 8 '
  'предложений из 10, в среднем 6.2. В отчете приведен лучший из этих запусков (random_state = 10), '
  'типичный результат хуже.')
p('Вывод: LDA нестабильна на таком маленьком тексте. Модель находит темы по словам, которые часто '
  'встречаются вместе, а здесь всего 10 коротких предложений и почти каждое слово встречается один раз, '
  'поэтому совместной встречаемости почти нет. На больших коллекциях документов (сотни и тысячи текстов) '
  'LDA выделяет темы гораздо надежнее.')
page_break()

# ================================ ЗАДАНИЕ 10 ================================
res = json.load(open(RESULTS)) if os.path.exists(RESULTS) else None
if res is None:
    raise SystemExit('Сначала выполните task10/task10_sentiment_bert.ipynb: нужен results.json')
pct = lambda v: f'{100 * v:.2f} %'
cm = res['cm']

h1('10 Анализ тональности с помощью BERT (Hugging Face)')
h2('10.1 Задача NLP')
p('Выбрана задача анализа тональности (sentiment analysis): по короткому отзыву о фильме определить, '
  'положительный он или отрицательный. Это бинарная классификация текста. Задача выбрана, чтобы сравнить '
  'современный трансформер с наивным байесовским классификатором «мешка слов» из задания 8, который '
  'решает ту же задачу.')

h2('10.2 Датасет и предобработка')
p('Использован датасет SST-2 (Stanford Sentiment Treebank v2, stanfordnlp/sst2) из Hugging Face: '
  'предложения из рецензий на фильмы с метками negative (0) / positive (1). Метки официальной тестовой '
  'части скрыты (она используется для рейтинга GLUE), поэтому данные разбиты так, как показано в '
  'таблице 9.')
table('Разбиение датасета SST-2',
      ['Выборка', 'Источник', 'Предложений'],
      [['train', '20 000 случайных предложений из официального train', '20 000'],
       ['validation', 'еще 2 000 предложений из train, не пересекаются с обучающими', '2 000'],
       ['test', 'официальная часть validation, при обучении не используется', '872']],
      widths=[2.5, 10, 3])
p('Классы почти сбалансированы: положительных 55.3 % в train, 53.8 % в validation, 50.9 % в test. '
  'Важная особенность SST-2: обучающая часть содержит не только полные предложения, но и короткие '
  'фразы и их фрагменты («be fruitful», «soulful and»), а официальная validation, взятая мной как test, '
  '— только полные предложения рецензий. Предобработка выполнена токенизатором AutoTokenizer '
  'для distilbert-base-uncased: текст приводится к нижнему регистру и разбивается алгоритмом WordPiece, '
  'редкие слова делятся на части с префиксом «##», в начало добавляется служебный токен [CLS], в конец — '
  '[SEP]. Например, слово «unconvincing» разбивается на «un», «##con», «##vin», «##cing». Средняя длина '
  'текста в обучающей выборке — 13.3 токена, у 95 % текстов не больше 33, максимум 65, поэтому длина '
  'ограничена 64 токенами. Дополнение до одинаковой длины '
  'выполняется динамически внутри каждого батча (DataCollatorWithPadding). Описание датасета и пример '
  'токенизации приведены на рисунках 11 и 12.')
figure('ячейка с описанием датасета (load_dataset, размеры выборок, примеры)', 'Датасет SST-2 и разбиение на выборки')
figure('ячейка с токенизатором (Tokens, Input ids, длины)', 'Предобработка текста токенизатором AutoTokenizer')

h2('10.3 Модель и процедура дообучения')
p(f'Модель — DistilBERT (distilbert-base-uncased, {res["n_params_m"]:.1f} млн параметров): облегченная '
  'версия BERT, полученная дистилляцией знаний. Она содержит 6 слоев трансформера вместо 12, работает '
  'примерно на 60 % быстрее и сохраняет около 97 % качества BERT. Каждый слой состоит из механизма '
  'многоголового самовнимания (self-attention), который позволяет каждому слову учитывать все остальные '
  'слова предложения, и полносвязного блока. Модель предобучена на больших корпусах английского текста '
  'задачей восстановления пропущенных слов, поэтому уже «понимает» язык.')
p('Класс AutoModelForSequenceClassification добавляет поверх представления токена [CLS] новую '
  'классификационную голову на 2 класса. При дообучении (fine-tuning) обновляются все веса модели. '
  'Параметры: оптимизатор AdamW, learning rate 2·10⁻⁵ с warmup 6 % и линейным затуханием, weight decay '
  f'0.01, 2 эпохи, batch size 32. Обучение заняло {res["train_time_min"]:.1f} мин. Для сравнения перед '
  'дообучением измерено качество модели со случайной головой (рисунок 13). Ход обучения и кривая потерь '
  'приведены на рисунках 14 и 15.')
figure('ячейка с метриками до дообучения (Parameters, Before fine-tuning)', 'Модель до дообучения')
figure('ячейка обучения (Training time, Validation after each epoch)', 'Дообучение: метрики на валидации по эпохам')
figure('график кривой обучения (train loss / validation loss)', 'Кривая обучения')

h2('10.4–10.5 Метрики валидации и теста')
p('Метрики модели до и после дообучения приведены в таблице 10 и на рисунке 16, матрица ошибок и '
  'примеры ошибок — на рисунке 17.')
rows = [['До дообучения (тест)', pct(res['before']['accuracy']), pct(res['before']['f1'])]]
for e in res['val_per_epoch']:
    rows.append([f'Валидация, эпоха {e["epoch"]:.0f}', pct(e['accuracy']), pct(e['f1'])])
rows += [['Валидация (итог, 2 000)', pct(res['val']['accuracy']), pct(res['val']['f1'])],
         ['Тест (872)', pct(res['test']['accuracy']), pct(res['test']['f1'])]]
table('Метрики модели', ['Выборка', 'Accuracy', 'F1'], rows, widths=[7, 4, 4])
figure('ячейка с итоговыми метриками и classification report', 'Метрики на валидационной и тестовой выборках')
figure('матрица ошибок и примеры ошибок', 'Матрица ошибок на тестовой выборке и примеры ошибок')

rp = res['report']
p(f'На тестовой выборке достигнуты accuracy = {pct(res["test"]["accuracy"])} и F1 = '
  f'{pct(res["test"]["f1"])}, тогда как до дообучения accuracy была {pct(res["before"]["accuracy"])}: '
  'со случайной классификационной головой модель угадывает хуже монетки и почти всё относит к одному '
  'классу (F1 = ' + f'{res["before"]["f1"]:.3f}). Уже после первой эпохи accuracy на валидации превысила '
  '90 %: предобученный DistilBERT уже «понимает» язык, и дообучению нужно лишь научить голову '
  'использовать его представления.')
p(f'Accuracy на тесте ({pct(res["test"]["accuracy"])}) ниже, чем на валидации '
  f'({pct(res["val"]["accuracy"])}). Это не переобучение: потери на валидации снизились от первой эпохи ко '
  f'второй ({res["val_per_epoch"][0]["loss"]:.3f} → {res["val_per_epoch"][1]["loss"]:.3f}). '
  'Валидационная выборка взята из той же части train, что и обучающая, и тоже содержит много коротких '
  'фраз, а тест состоит из полных и более сложных предложений с противопоставлениями и иронией. '
  'Опубликованные результаты DistilBERT на SST-2 (около 91 %) получены при обучении на всех 67 тысячах '
  'примеров; я использовала 20 тысяч, что объясняет оставшуюся разницу. Из 872 тестовых предложений ошибочно классифицировано '
  f'{res["n_errors"]}: {cm[0][1]} отрицательных отзывов приняты за положительные и {cm[1][0]} '
  f'положительных — за отрицательные. Precision и recall классов близки (negative: '
  f'{rp["negative"]["precision"]:.3f} / {rp["negative"]["recall"]:.3f}, positive: '
  f'{rp["positive"]["precision"]:.3f} / {rp["positive"]["recall"]:.3f}), то есть, в отличие от наивного '
  'Байеса из задания 8, перекоса в пользу одного класса нет.')

h2('10.6 Инференс на произвольных текстах и анализ')
p('Модель проверена на 8 текстах, составленных вручную и не входящих в датасет; среди них есть сложные '
  'случаи — отрицание, смешанная оценка, сарказм. Результаты приведены на рисунке 18 и в таблице 11.')
figure('ячейка с предсказаниями для произвольных текстов', 'Предсказания модели для произвольных текстов')
table('Предсказания для произвольных текстов',
      ['Текст', 'Предсказание', 'P(positive)'],
      [[c['text'], c['label'], f'{c["p_pos"]:.3f}'] for c in res['custom']], widths=[10, 3, 2.5])
rich([('Анализ (п. 10.6). ', 'b'),
      'Модель правильно определила тональность 6 из 8 текстов, причем гораздо увереннее наивного Байеса '
      'из задания 8 на тех же отзывах: «The costumes in this movie were great» — 0.996 против 0.59, '
      '«…the story was terrible…» — 0.992 против 0.80.'])
bullets([
    [('Отрицание. ', 'b'), '«The plot was not bad at all» — положительный (0.84). Наивный Байес из задания 8 '
     'ошибся на этой фразе, потому что видел только слово «bad». BERT учитывает контекст: механизм '
     'внимания связывает «not» с «bad», и модель понимает, что «not bad» — это похвала.'],
    [('Противопоставление. ', 'b'), '«The acting was good, but the plot made no sense at all» — '
     'отрицательный (0.99), «I expected to hate it, but it turned out to be surprisingly charming» — '
     'положительный (0.996). Модель понимает, что после «but» стоит главная оценка, и не путается из-за '
     'слов «good» и «hate» в первой части.'],
    [('Сарказм — ошибка. ', 'b'), '«Oh great, another two hours of my life I will never get back» модель '
     'считает положительным с уверенностью 0.97. Буквально здесь нет отрицательных слов, а сарказм '
     'требует понимания ситуации; в SST-2 таких примеров почти нет, поэтому модель видит только «great».'],
    [('Двойное отрицание — спорный случай. ', 'b'), '«Not the worst film I have seen this year» — '
     'отрицательный (0.88). Фраза означает сдержанную похвалу, но слово «worst» перевешивает. Такие '
     'конструкции сложны даже для людей, а в обучающих данных встречаются редко.'],
])
p('Ошибки на тестовой выборке (рисунок 17) — в основном сложные случаи того же рода: смешанные оценки '
  '(«admirable look…, but… uneven tone»), сравнения без оценочных слов («holden caulfield did it better»), '
  'ирония. Вывод: дообученный трансформер значительно превосходит модели «мешка слов», потому что '
  'учитывает порядок слов и контекст, но сарказм и тонкие смысловые конструкции остаются для него '
  'трудными. Улучшить результат можно, обучив модель на всех 67 тысячах примеров SST-2 или взяв более '
  'крупную модель (BERT-base, RoBERTa).')

# ========================================= ЗАКЛЮЧЕНИЕ =========================================
page_break()
h1('ЗАКЛЮЧЕНИЕ', center=True)
p('В ходе лабораторной работы были получены практические навыки обработки естественного языка: от '
  'базовой предобработки текста до дообучения современных трансформеров.')
p('В заданиях 1–5 изучена предобработка текста. Показано, что токенизаторы по-разному обрабатывают '
  'сокращения и знаки препинания (word_tokenize сохраняет смысловые единицы, WordPunctTokenizer режет '
  'всё по знакам), что стемминг быстро, но грубо отсекает окончания, а лемматизация дает настоящие слова, '
  'но требует знать часть речи. Модель Bag of Words показала, что «сырые» частоты переоценивают роль '
  'служебных слов.')
p('В заданиях 6–9 построены статистические модели. TF-IDF и мультиномиальный наивный Байес уверенно '
  'классифицируют тексты с характерной лексикой. Для определения пола по имени оптимально N = 2 последние '
  'буквы (точность 78.79 %). Сентимент-анализатор на наивном Байесе достиг точности 73.5 %, но смещен в '
  'сторону положительного класса и не понимает отрицаний. Тематическое моделирование LDA выделило '
  'исторические и математические темы, но на 10 коротких предложениях оказалось нестабильным (от 5 до 8 '
  'правильно сгруппированных предложений из 10 в зависимости от начального состояния).')
p(f'В задании 10 с помощью Hugging Face дообучена модель DistilBERT для анализа тональности на датасете '
  f'SST-2. За {res["train_time_min"]:.1f} минуты обучения на ноутбуке accuracy на тесте выросла с '
  f'{pct(res["before"]["accuracy"])} до {pct(res["test"]["accuracy"])}, F1 = {pct(res["test"]["f1"])}. '
  'В отличие от наивного Байеса, трансформер учитывает контекст: правильно понимает отрицание «not bad» '
  'и противопоставления с «but». Сарказм и тонкие смысловые конструкции остаются для модели '
  'сложными.')
p('Все поставленные задачи выполнены.')

doc.core_properties.author = 'Чурилина Полина Олеговна'
doc.core_properties.title = 'Отчет по лабораторной работе № 2'
out = os.path.join(HERE, 'Отчет_ЛР2_Чурилина_K3320.docx')
doc.save(out)
print('saved', out)
