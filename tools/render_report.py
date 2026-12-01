"""Xuất REPORT.md thành PDF A4 để kiểm tra giới hạn bốn trang.

Phụ thuộc tùy chọn: pip install reportlab pymupdf
Chạy: python -m tools.render_report
"""
import html
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether


def inline(text):
    """Đổi định dạng Markdown đơn giản sang định dạng Paragraph, giữ an toàn ký tự XML."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r'<font color="#334155">\1</font>', text)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def main():
    """Dàn trang UTF-8 bằng font Arial và render mọi trang để kiểm tra trực quan."""
    import pymupdf
    root = Path(__file__).resolve().parent.parent
    fontdir = Path('C:/Windows/Fonts')
    pdfmetrics.registerFont(TTFont('Arial',str(fontdir/'arial.ttf')))
    pdfmetrics.registerFont(TTFont('ArialBold',str(fontdir/'arialbd.ttf')))
    pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='ArialBold',italic='Arial',boldItalic='ArialBold')
    body = ParagraphStyle('Body',fontName='Arial',fontSize=9.3,leading=12,spaceAfter=4,alignment=TA_LEFT)
    table_style = ParagraphStyle('Cell',parent=body,fontSize=8,leading=10,spaceAfter=0)
    headings = {1:ParagraphStyle('Title',parent=body,fontName='ArialBold',fontSize=15,leading=18,spaceAfter=8),
                2:ParagraphStyle('Heading',parent=body,fontName='ArialBold',fontSize=10.5,leading=13,spaceBefore=7,spaceAfter=4,keepWithNext=True)}
    quote = ParagraphStyle('Quote',parent=body,leftIndent=8,rightIndent=5,fontSize=8.5,leading=10.5,textColor=colors.HexColor('#334155'))
    output = root/'output/pdf'
    output.mkdir(parents=True,exist_ok=True)
    pdfpath = output/'REPORT.pdf'
    document = SimpleDocTemplate(str(pdfpath),pagesize=A4,leftMargin=38,rightMargin=38,topMargin=34,bottomMargin=34,
                                 title='Báo cáo Lab Day 17 - Agent Knowledge Base',author='Hồ Quốc Toản')
    story=[]
    lines=(root/'REPORT.md').read_text(encoding='utf-8').splitlines()
    i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:
            i+=1
            continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[cell.strip() for cell in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',cell) for cell in row):
                    rows.append([Paragraph(inline(cell),table_style) for cell in row])
                i+=1
            n=len(rows[0])
            weights={2:[2.7,3.3],4:[1.5,1,1.5,1],5:[1,1.3,1,1,1.3],8:[1.2,.8,.8,.8,.7,1.25,1,.7]}.get(n,[1]*n)
            widths=[document.width*w/sum(weights) for w in weights]
            table=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e2e8f0')),
                                      ('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#64748b')),
                                      ('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#e2e8f0')),
                                      ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
                                      ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
            if story and isinstance(story[-1], Paragraph):
                story[-1].keepWithNext = True
            story.extend([KeepTogether([table]),Spacer(1,5)])
            continue
        heading=re.match(r'^(#{1,2}) (.*)',line)
        if heading:
            story.append(Paragraph(inline(heading.group(2)),headings[len(heading.group(1))]))
        elif line.startswith('> '):
            story.append(Paragraph(inline(line[2:]),quote))
        else:
            # Các đoạn trong REPORT.md nằm trên từng dòng; xuống dòng cứng giữ phân đoạn.
            story.append(Paragraph(inline(line),body))
        i+=1

    def footer(canvas,doc):
        """Thêm số trang và tên báo cáo ở chân trang, ngoài vùng nội dung."""
        canvas.setFont('Arial',7.5)
        canvas.setFillColor(colors.HexColor('#64748b'))
        canvas.drawString(38,19,'AI20K K5 - Day 17 - Track 3')
        canvas.drawRightString(A4[0]-38,19,f'Trang {doc.page}')
    document.build(story,onFirstPage=footer,onLaterPages=footer)
    rendered=root/'tmp/pdfs'
    rendered.mkdir(parents=True,exist_ok=True)
    with pymupdf.open(pdfpath) as pdf:
        print('PDF pages:',len(pdf))
        for i,page in enumerate(pdf):
            page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(str(rendered/f'report-{i+1}.png'))
            text=page.get_text()
            assert '\ufffd' not in text
        assert len(pdf)<=4,'Report exceeds four pages'
    print('PDF:',pdfpath)


if __name__=='__main__':
    main()
