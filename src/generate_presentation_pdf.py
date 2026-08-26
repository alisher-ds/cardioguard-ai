import os
import sys
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle, FancyBboxPatch

# UTF-8 output
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

def create_presentation_pdf(output_pdf_path, assets_dir):
    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)
    
    # 16:9 Presentation Aspect Ratio (16 x 9 inches)
    SLIDE_WIDTH, SLIDE_HEIGHT = 16, 9
    
    # Color Palette (Futuristic Dark Healthcare Theme)
    BG_COLOR = "#0b1329"        # Deep slate void
    CARD_BG = "#131f37"         # Card background
    CARD_BORDER = "#233554"     # Card border
    ACCENT_GREEN = "#10b981"    # Emerald
    ACCENT_CYAN = "#38bdf8"     # Cyan
    ACCENT_ROSE = "#f43f5e"     # Rose
    ACCENT_AMBER = "#f59e0b"    # Amber
    TEXT_WHITE = "#f8fafc"      # White
    TEXT_MUTED = "#94a3b8"      # Light slate
    
    with PdfPages(output_pdf_path) as pdf:
        
        def new_slide(category, title, slide_num):
            fig, ax = plt.subplots(figsize=(SLIDE_WIDTH, SLIDE_HEIGHT), dpi=150)
            ax.set_xlim(0, SLIDE_WIDTH)
            ax.set_ylim(0, SLIDE_HEIGHT)
            ax.axis('off')
            
            # Background
            fig.patch.set_facecolor(BG_COLOR)
            ax.set_facecolor(BG_COLOR)
            
            # Header Bar
            ax.text(0.8, 8.35, category.upper(), fontsize=11, fontweight='bold', color=ACCENT_CYAN, family='sans-serif')
            ax.text(0.8, 7.85, title, fontsize=22, fontweight='bold', color=TEXT_WHITE, family='sans-serif')
            
            # Header underline accent
            ax.plot([0.8, 15.2], [7.55, 7.55], color=CARD_BORDER, linewidth=1.5)
            ax.plot([0.8, 2.5], [7.55, 7.55], color=ACCENT_GREEN, linewidth=3)
            
            # Footer Ribbon
            ax.plot([0.8, 15.2], [0.65, 0.65], color=CARD_BORDER, linewidth=1)
            ax.text(0.8, 0.35, "🩺 CardioGuard AI — Najot Ta'lim ML Capstone Loyihasi", fontsize=10, color=TEXT_MUTED, family='sans-serif')
            ax.text(14.5, 0.35, f"{slide_num:02d} / 12", fontsize=11, fontweight='bold', color=ACCENT_CYAN, family='sans-serif')
            
            return fig, ax

        def draw_card(ax, x, y, w, h, bg=CARD_BG, border=CARD_BORDER):
            box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.3",
                                 facecolor=bg, edgecolor=border, linewidth=1.5, zorder=1)
            ax.add_patch(box)

        # ==================== SLIDE 1: COVER ====================
        fig, ax = plt.subplots(figsize=(SLIDE_WIDTH, SLIDE_HEIGHT), dpi=150)
        ax.set_xlim(0, SLIDE_WIDTH); ax.set_ylim(0, SLIDE_HEIGHT); ax.axis('off')
        fig.patch.set_facecolor(BG_COLOR); ax.set_facecolor(BG_COLOR)
        
        # Glow Circles
        circle1 = plt.Circle((13.5, 6.5), 3.5, color=ACCENT_CYAN, alpha=0.06)
        circle2 = plt.Circle((2.5, 2.5), 3.0, color=ACCENT_GREEN, alpha=0.06)
        ax.add_patch(circle1); ax.add_patch(circle2)
        
        draw_card(ax, 1.2, 1.2, 13.6, 6.6, bg="#0d1830", border=CARD_BORDER)
        
        ax.text(8.0, 6.4, "NAJOT TA'LIM — MACHINE LEARNING CAPSTONE", fontsize=13, fontweight='bold', color=ACCENT_CYAN, ha='center')
        ax.text(8.0, 5.2, "CardioGuard AI", fontsize=42, fontweight='bold', color=TEXT_WHITE, ha='center')
        ax.text(8.0, 4.3, "Sun'iy intellekt yordamida yurak-qon tomir kasalliklarini erta diagnostika qilish tizimi", fontsize=16, color=ACCENT_GREEN, ha='center', style='italic')
        
        ax.plot([4.0, 12.0], [3.7, 3.7], color=CARD_BORDER, linewidth=1.5)
        
        ax.text(8.0, 3.1, "70,000 bemor ma'lumotlari asosida 6 xil ML modeli sinovi, 83% ROC-AUC va interaktiv ilova", fontsize=13, color=TEXT_MUTED, ha='center')
        ax.text(8.0, 2.1, "Mualliflar: Alisher Tuychiyev & Jamoa  |  2026", fontsize=13, fontweight='bold', color=TEXT_WHITE, ha='center')
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 2: PROBLEM ====================
        fig, ax = new_slide("Muammo Tavsifi", "Insoniyat Salomatligining 1-Raqamli Xavfi", 2)
        
        # 3 Challenge Cards
        draw_card(ax, 0.8, 2.0, 4.4, 5.0)
        ax.text(1.2, 6.4, "⚠️ Yashirin Kechish", fontsize=16, fontweight='bold', color=ACCENT_ROSE)
        ax.text(1.2, 5.4, "Yurak-qon tomir kasalliklari\ndastlabki bosqichlarda\nbilintirmasdan rivojlanadi.\nInsonlar faqat infarkt yoki\ninsult bo'lgandagina bilishadi.", fontsize=12, color=TEXT_MUTED, linespacing=1.6)
        
        draw_card(ax, 5.8, 2.0, 4.4, 5.0)
        ax.text(6.2, 6.4, "⏱️ Kech Diagnostika", fontsize=16, fontweight='bold', color=ACCENT_AMBER)
        ax.text(6.2, 5.4, "Poliklinikalarda navbatlar\nva laboratoriya tahlillarining\nuzoq vaqt talab qilishi\nprofilaktikani o'z vaqtida\no'tkazishga to'sqinlik qiladi.", fontsize=12, color=TEXT_MUTED, linespacing=1.6)
        
        draw_card(ax, 10.8, 2.0, 4.4, 5.0)
        ax.text(11.2, 6.4, "📉 Resurs Cheklovi", fontsize=16, fontweight='bold', color=ACCENT_CYAN)
        ax.text(11.2, 5.4, "Har bir fuqaroni kardiolog\nko'rigidan o'tkazish uchun\nmutaxassislar va qimmatbaho\nuskunalar soni cheklangan.", fontsize=12, color=TEXT_MUTED, linespacing=1.6)
        
        # Source box
        draw_card(ax, 0.8, 0.9, 14.4, 0.8, bg="#0d1830")
        ax.text(1.2, 1.3, "🌐 Rasmiy Manbalar: Jahon Sog'liqni Saqlash Tashkiloti (WHO) & O'zbekiston SSV Hisobotlari", fontsize=11, color=TEXT_MUTED)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 3: SCOPE ====================
        fig, ax = new_slide("Muammoning Qamrovi", "Raqamlar va Statistika nima deydi?", 3)
        
        # 3 Big Stat Boxes
        draw_card(ax, 0.8, 4.3, 4.4, 2.8, bg="#1a1c3b", border=ACCENT_ROSE)
        ax.text(3.0, 6.2, "17.9 mln", fontsize=32, fontweight='bold', color=ACCENT_ROSE, ha='center')
        ax.text(3.0, 5.2, "Dunyoda har yili o'lim", fontsize=13, fontweight='bold', color=TEXT_WHITE, ha='center')
        ax.text(3.0, 4.7, "Jami global o'limlarning 32%i (JSST)", fontsize=11, color=TEXT_MUTED, ha='center')
        
        draw_card(ax, 5.8, 4.3, 4.4, 2.8, bg="#1a273b", border=ACCENT_AMBER)
        ax.text(8.0, 6.2, "60.8%", fontsize=32, fontweight='bold', color=ACCENT_AMBER, ha='center')
        ax.text(8.0, 5.2, "O'zbekistondagi o'lim ulushi", fontsize=13, fontweight='bold', color=TEXT_WHITE, ha='center')
        ax.text(8.0, 4.7, "Yiliga 100,000+ vatandoshimiz (stat.uz)", fontsize=11, color=TEXT_MUTED, ha='center')
        
        draw_card(ax, 10.8, 4.3, 4.4, 2.8, bg="#102e3b", border=ACCENT_GREEN)
        ax.text(13.0, 6.2, "80%+", fontsize=32, fontweight='bold', color=ACCENT_GREEN, ha='center')
        ax.text(13.0, 5.2, "Oldini olish mumkin", fontsize=13, fontweight='bold', color=TEXT_WHITE, ha='center')
        ax.text(13.0, 4.7, "Erta diagnostika va profilaktika bilan", fontsize=11, color=TEXT_MUTED, ha='center')
        
        # Bottom Summary Card
        draw_card(ax, 0.8, 1.2, 14.4, 2.6)
        ax.text(1.2, 3.2, "💡 Xulosa va Zaruriyat:", fontsize=15, fontweight='bold', color=ACCENT_CYAN)
        ax.text(1.2, 2.4, "O'zbekistonda har 10 ta o'lim holatining 6 tasi aynan qon aylanish tizimi kasalliklariga to'g'ri keladi.\nAgar xavf erta bosqichda aniqlanib, turmush tarzi o'zgartirilsa — 10 minglab insonlar hayotini saqlab qolish mumkin!",
                fontsize=13, color=TEXT_WHITE, linespacing=1.6)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 4: SOLUTION ====================
        fig, ax = new_slide("Bizning Yechim", "CardioGuard AI — Intellektual Qaror Qabul Qilish Tizimi", 4)
        
        draw_card(ax, 0.8, 1.5, 6.8, 5.5)
        ax.text(1.2, 6.3, "🎯 Platforma Qanday Ishlaydi?", fontsize=16, fontweight='bold', color=ACCENT_GREEN)
        ax.text(1.2, 5.5, "• Bemorning 11 ta oddiy ko'rsatkichini qabul qiladi\n  (yosh, jins, bo'y, vazn, qon bosimi, laboratoriya)", fontsize=12, color=TEXT_WHITE, linespacing=1.5)
        ax.text(1.2, 4.4, "• Qon bosimi va BMI formulalarini hisoblaydi\n  (Mean Arterial Pressure, Pulse Pressure, BMI)", fontsize=12, color=TEXT_WHITE, linespacing=1.5)
        ax.text(1.2, 3.3, "• 3 soniya ichida individual xavf foizini beradi", fontsize=12, color=TEXT_WHITE, linespacing=1.5)
        ax.text(1.2, 2.4, "• Shaxsiy klinik va hayot tarzi tavsiyalarini tuzadi", fontsize=12, color=TEXT_WHITE, linespacing=1.5)
        
        draw_card(ax, 8.2, 1.5, 7.0, 5.5)
        ax.text(8.6, 6.3, "🏥 Kimlar Uchun Mo'ljallangan?", fontsize=16, fontweight='bold', color=ACCENT_CYAN)
        ax.text(8.6, 5.4, "1. Birlamchi Poliklinikalar va Shifokorlar:\n   Bemorlarni erta saralash (triage) va tekshirish.", fontsize=12, color=TEXT_MUTED, linespacing=1.5)
        ax.text(8.6, 4.1, "2. Sug'urta va Korxonalar:\n   Xodimlar o'rtasida ommaviy profilaktik skrining.", fontsize=12, color=TEXT_MUTED, linespacing=1.5)
        ax.text(8.6, 2.8, "3. Oddiy Fuqarolar:\n   O'z sog'lig'ini uydan chiqmasdan nazorat qilish.", fontsize=12, color=TEXT_MUTED, linespacing=1.5)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 5: STATISTIKA / EDA ====================
        fig, ax = new_slide("Ma'lumotlar Tahlili", "70,000 Bemor Tahlilidan Olingan Statistik Xulosalar", 5)
        
        # Load and embed chart 02 and chart 04
        img1_path = os.path.join(assets_dir, '02_age_and_gender_risk.png')
        img2_path = os.path.join(assets_dir, '04_bmi_vs_cholesterol_risk.png')
        
        if os.path.exists(img1_path):
            img1 = mpimg.imread(img1_path)
            ax.imshow(img1, extent=[0.8, 7.6, 2.0, 6.8], zorder=2)
            
        if os.path.exists(img2_path):
            img2 = mpimg.imread(img2_path)
            ax.imshow(img2, extent=[8.2, 15.2, 2.0, 6.8], zorder=2)
            
        draw_card(ax, 0.8, 0.9, 14.4, 0.9, bg="#0d1830")
        ax.text(1.2, 1.35, "📌 Xulosa: 50 yoshdan keyin xavf 2 barobarga oshadi. Semizlik (BMI > 30) va yuqori xolesterin xavfni 72% gacha ko'taradi.", fontsize=11, fontweight='bold', color=ACCENT_GREEN)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 6: DATA PREPARATION ====================
        fig, ax = new_slide("Data Preparation", "Ma'lumotlarni Tozalash va Xususiyatlar Muhandisligi", 6)
        
        # Embedded Before/After Chart
        img3_path = os.path.join(assets_dir, '03_blood_pressure_outliers_before_after.png')
        if os.path.exists(img3_path):
            img3 = mpimg.imread(img3_path)
            ax.imshow(img3, extent=[0.8, 8.4, 1.8, 6.8], zorder=2)
            
        # Data prep text card
        draw_card(ax, 8.8, 1.8, 6.4, 5.0)
        ax.text(9.2, 6.3, "🧹 Bajarilgan Tozalash Bosqichlari:", fontsize=14, fontweight='bold', color=ACCENT_CYAN)
        ax.text(9.2, 5.6, "• 120 ta dublikat qator olib tashlandi", fontsize=11, color=TEXT_WHITE)
        ax.text(9.2, 5.0, "• 802 ta bo'sh qiymat (Missing values) to'ldirildi", fontsize=11, color=TEXT_WHITE)
        ax.text(9.2, 4.4, "• 1,679 ta anomal fiziologik o'lchov tozalandi", fontsize=11, color=TEXT_WHITE)
        
        ax.text(9.2, 3.6, "🛠️ Feature Engineering (Yangi ustunlar):", fontsize=14, fontweight='bold', color=ACCENT_GREEN)
        ax.text(9.2, 2.9, "• BMI = Weight / (Height / 100)²", fontsize=11, color=TEXT_MUTED)
        ax.text(9.2, 2.3, "• MAP = (2 × Diastolic + Systolic) / 3", fontsize=11, color=TEXT_MUTED)
        ax.text(9.2, 1.7, "• Pulse Pressure = Systolic - Diastolic", fontsize=11, color=TEXT_MUTED)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 7: MODEL TRAINING & BENCHMARK ====================
        fig, ax = new_slide("Model Training", "6 xil Mashinani O'rganish Modellari Sinovi", 7)
        
        img7_path = os.path.join(assets_dir, '07_model_comparison_metrics.png')
        img8_path = os.path.join(assets_dir, '08_roc_curves.png')
        
        if os.path.exists(img7_path):
            img7 = mpimg.imread(img7_path)
            ax.imshow(img7, extent=[0.8, 8.2, 2.0, 6.8], zorder=2)
            
        if os.path.exists(img8_path):
            img8 = mpimg.imread(img8_path)
            ax.imshow(img8, extent=[8.6, 15.2, 2.0, 6.8], zorder=2)
            
        draw_card(ax, 0.8, 0.9, 14.4, 0.9, bg="#0d1830")
        ax.text(1.2, 1.35, "🏆 G'olib Model: LightGBM (Optimized) — Accuracy: 74.6%, Recall (Sezuvchanlik): 78.0%, ROC-AUC: 82.9%", fontsize=12, fontweight='bold', color=ACCENT_GREEN)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 8: APP DEMO ====================
        fig, ax = new_slide("Tayyorlangan Ilova", "CardioGuard AI Interaktiv Veb-Platformasi", 8)
        
        draw_card(ax, 0.8, 1.5, 4.4, 5.5)
        ax.text(1.2, 6.3, "🖥️ Interaktiv UI", fontsize=16, fontweight='bold', color=ACCENT_GREEN)
        ax.text(1.2, 5.3, "Bemor ko'rsatkichlarini\nkiritish bilan darhol\nrangli xavf darajasini\nva foizini hisoblaydi.", fontsize=12, color=TEXT_WHITE, linespacing=1.6)
        
        draw_card(ax, 5.8, 1.5, 4.4, 5.5)
        ax.text(6.2, 6.3, "🩺 Shaxsiy Tavsiyalar", fontsize=16, fontweight='bold', color=ACCENT_CYAN)
        ax.text(6.2, 5.3, "Qon bosimi, BMI va\nxolesterin darajasiga\nqarab avtomatlashtirilgan\nklinik maslahatlar beradi.", fontsize=12, color=TEXT_WHITE, linespacing=1.6)
        
        draw_card(ax, 10.8, 1.5, 4.4, 5.5)
        ax.text(11.2, 6.3, "📂 Batch Screening", fontsize=16, fontweight='bold', color=ACCENT_AMBER)
        ax.text(11.2, 5.3, "Katta korxonalar va\npoliklinikalar uchun\nyuzlab bemorlarni CSV\norqali ommaviy tekshiradi.", fontsize=12, color=TEXT_WHITE, linespacing=1.6)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 9: CHALLENGES ====================
        fig, ax = new_slide("Loyiha Qiyinchiliklari", "Duch Kelgan Murakkabliklar va Bizning Yechimlar", 9)
        
        draw_card(ax, 0.8, 5.0, 14.4, 2.0)
        ax.text(1.2, 6.3, "1. Tibbiy Ma'lumotlardagi Shovqin (Medical Noise & Typo Inversions)", fontsize=14, fontweight='bold', color=ACCENT_ROSE)
        ax.text(1.2, 5.4, "Muammo: Qon bosimi -150 yoki 16,000 deb kiritilgan xatolar.  Yechim: Qat'iy fiziologik mantiqiy filtr ishlab chiqildi.", fontsize=12, color=TEXT_WHITE)
        
        draw_card(ax, 0.8, 2.8, 14.4, 2.0)
        ax.text(1.2, 4.1, "2. Metrikalar Balansi (Recall vs Precision)", fontsize=14, fontweight='bold', color=ACCENT_AMBER)
        ax.text(1.2, 3.2, "Muammo: Tibbiyotda kasallikni o'tkazib yubormaslik (Recall) muhim.  Yechim: Threshold sozlanib, Recall 78% ga yetkazildi.", fontsize=12, color=TEXT_WHITE)
        
        draw_card(ax, 0.8, 0.9, 14.4, 1.7)
        ax.text(1.2, 2.0, "3. Model Tushunarliligi (Explainability)", fontsize=14, fontweight='bold', color=ACCENT_CYAN)
        ax.text(1.2, 1.3, "Yechim: Feature Importance tahlili orqali shifokorlarga qaror qanday qabul qilingani shaffof ko'rsatildi.", fontsize=12, color=TEXT_WHITE)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 10: ROADMAP ====================
        fig, ax = new_slide("Kelajakdagi Rejalar", "CardioGuard AI Loyihasining Kelgusi Bosqichlari", 10)
        
        draw_card(ax, 0.8, 4.5, 6.8, 2.5)
        ax.text(1.2, 6.3, "1. 🩺 EKG & Kardiogramma (Deep Learning)", fontsize=14, fontweight='bold', color=ACCENT_GREEN)
        ax.text(1.2, 5.2, "CNN modellari yordamida EKG tasvirlari\nva yurak ritmlarini tahlil qilish.", fontsize=12, color=TEXT_MUTED, linespacing=1.4)
        
        draw_card(ax, 8.4, 4.5, 6.8, 2.5)
        ax.text(8.8, 6.3, "2. 📱 Telegram Mini App & Bot", fontsize=14, fontweight='bold', color=ACCENT_CYAN)
        ax.text(8.8, 5.2, "Har bir fuqaro o'z telefonida 1 daqiqada\nsalomatlik testidan o'tishi uchun qulay ilova.", fontsize=12, color=TEXT_MUTED, linespacing=1.4)
        
        draw_card(ax, 0.8, 1.5, 6.8, 2.5)
        ax.text(1.2, 3.3, "3. ⌚ Aqlli Soatlar (Smart Watch)", fontsize=14, fontweight='bold', color=ACCENT_AMBER)
        ax.text(1.2, 2.2, "Apple Watch / Galaxy Watch orqali pulsni\nreal vaqtda monitoring qilish.", fontsize=12, color=TEXT_MUTED, linespacing=1.4)
        
        draw_card(ax, 8.4, 1.5, 6.8, 2.5)
        ax.text(8.8, 3.3, "4. 🏥 EMR / Poliklinika Integratsiyasi", fontsize=14, fontweight='bold', color=ACCENT_ROSE)
        ax.text(8.8, 2.2, "O'zbekiston yagona elektron tibbiy kartalar\ntizimiga to'g'ridan-to'g'ri ulash.", fontsize=12, color=TEXT_MUTED, linespacing=1.4)
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 11: DILDAGI SO'ZLAR ====================
        fig, ax = new_slide("Xulosa", "Texnologiya — Inson Hayoti Xizmatida", 11)
        
        draw_card(ax, 1.5, 2.0, 13.0, 5.0, bg="#0d1830", border=ACCENT_GREEN)
        
        ax.text(8.0, 5.5, '"Dasturlash va Machine Learning shunchaki quruq raqamlar emas.', fontsize=18, color=TEXT_WHITE, ha='center', style='italic')
        ax.text(8.0, 4.6, "Agar biz yaratgan algoritm bittagina insonning infarkt bo'lishining", fontsize=18, color=TEXT_WHITE, ha='center', style='italic')
        ax.text(8.0, 3.7, "oldini olsa va hayotini saqlab qolsa — demak, barcha mehnatimiz", fontsize=18, color=TEXT_WHITE, ha='center', style='italic')
        ax.text(8.0, 2.8, 'o\'z samarasini bergan bo\'ladi."', fontsize=18, fontweight='bold', color=ACCENT_GREEN, ha='center')
        
        pdf.savefig(fig); plt.close(fig)

        # ==================== SLIDE 12: TEAM & CONTACTS ====================
        fig, ax = new_slide("Bizning Jamoa", "E'tiboringiz Uchun Rahmat! Savollarga Tayyormiz.", 12)
        
        draw_card(ax, 0.8, 2.0, 6.8, 5.0)
        ax.text(1.2, 6.2, "👥 Jamoa Tarkibi:", fontsize=16, fontweight='bold', color=ACCENT_CYAN)
        ax.text(1.2, 5.2, "• Alisher Tuychiyev — ML & Data Science Lead", fontsize=13, fontweight='bold', color=TEXT_WHITE)
        ax.text(1.2, 4.3, "• Jamoa A'zolari — Data Analyst, Full-Stack Dev", fontsize=13, color=TEXT_MUTED)
        ax.text(1.2, 3.2, "🏢 Muassasa: Najot Ta'lim", fontsize=13, color=TEXT_WHITE)
        
        draw_card(ax, 8.4, 2.0, 6.8, 5.0)
        ax.text(8.8, 6.2, "🔗 Loyiha Havolalari:", fontsize=16, fontweight='bold', color=ACCENT_GREEN)
        ax.text(8.8, 5.2, "• GitHub: github.com/alisher-ds/cardioguard-ai", fontsize=12, color=TEXT_WHITE)
        ax.text(8.8, 4.3, "• LinkedIn: linkedin.com/in/alisher-tuychiyev", fontsize=12, color=TEXT_WHITE)
        ax.text(8.8, 3.2, "• Telegram: @Alisher_Tuychiyev", fontsize=12, color=TEXT_WHITE)
        ax.text(8.8, 2.4, "• Veb Demo: http://localhost:8501", fontsize=12, color=ACCENT_CYAN)
        
        pdf.savefig(fig); plt.close(fig)

    print(f"Generated 12-slide PDF Presentation at: {output_pdf_path}")

if __name__ == '__main__':
    create_presentation_pdf(
        output_pdf_path='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/docs/CardioGuard_AI_Presentation.pdf',
        assets_dir='C:/Users/user/.gemini/antigravity/scratch/cardioguard_ml/presentation_assets'
    )
