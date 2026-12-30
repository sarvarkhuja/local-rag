import { Language } from "./types";

export const translations = {
  en: {
    // Common
    appTitle: "SoliqSmart",
    loading: "Loading...",
    save: "Save",
    cancel: "Cancel",
    submit: "Submit",
    download: "Download",
    upload: "Upload",
    success: "Success!",
    error: "Error",

    // Navigation
    home: "Home",
    chat: "AI Assistant",
    terms: "Terms",
    uploadDocuments: "Upload Documents",
    optimization: "Tax Optimization",
    form: "Tax Form",

    // Language Selector
    language: "Language",
    english: "English",
    uzbek: "O'zbekcha",
    russian: "Русский",

    // Authentication
    login: "Login",
    signup: "Sign Up",
    email: "Email",
    password: "Password"!,
    confirmPassword: "Confirm Password",
    phone: "Phone Number",
    authTitle: "Account Access",
    authSubtitle: "Sign in or create an account to continue",
    noAccount: "Don't have an account?",
    haveAccount: "Already have an account?",
    loginFailed: "Login failed. Please check your credentials.",
    signupFailed: "Signup failed. Please try again.",
    passwordMismatch: "Passwords do not match",

    // Hero Section
    heroTitle: "Smart Tax Solutions for Uzbekistani Businesses",
    heroSubtitle:
      "Optimize your tax strategy, simplify filings, and maximize your business potential with AI-powered assistance",
    getStarted: "Get Started",
    learnMore: "Learn More",

    // Features
    featuresTitle: "Simplify Your Tax Management",
    aiAssistantTitle: "AI Tax Assistant",
    aiAssistantDesc:
      "Get instant answers to your tax questions from our intelligent chatbot",
    uploadTitle: "Document Upload",
    uploadDesc: "Securely upload and analyze your financial documents",
    optimizationTitle: "Tax Optimization",
    optimizationDesc:
      "Discover personalized strategies to minimize your tax liability",
    formTitle: "Tax Form Generator",
    formDesc: "Generate ready-to-submit forms for my.soliq.uz",

    // Chat Assistant
    chatTitle: "AI Tax Assistant",
    chatSubtitle: "Ask any tax-related questions for your Uzbekistani business",
    chatPlaceholder: "Ask about VAT, income tax, deductions...",
    chatSend: "Send",
    chatClear: "Clear Chat",
    loginPrompt: "Please login to continue using the assistant",

    // File Upload
    uploadSubtitle: "Upload your financial documents for analysis",
    dragDropTitle: "Drag and drop files here",
    dragDropSubtitle: "or click to browse",
    uploadingStatus: "Uploading...",
    uploadSuccess: "Upload successful!",
    uploadError: "Upload failed",
    supportedFormats: "Supported formats: PDF, XLSX, CSV, JPG",
    analyzingDocument: "Analyzing document...",
    analysisComplete: "Analysis complete!",

    // Tax Optimization
    optimizationSubtitle: "Custom recommendations to reduce your tax burden",
    savingsTitle: "Potential Savings",
    implementationTitle: "Implementation",
    complexityTitle: "Complexity",
    easy: "Easy",
    medium: "Medium",
    complex: "Complex",

    // Tax Form
    formSubtitle: "Fill out the form to generate an XLSX file for my.soliq.uz",
    companyInfo: "Company Information",
    companyName: "Company Name",
    tin: "Tax Identification Number",
    businessType: "Business Type",
    financialInfo: "Financial Information",
    revenue: "Revenue (UZS)",
    expenses: "Expenses (UZS)",
    officeCosts: "Office Costs",
    marketing: "Marketing",
    salaries: "Salaries",
    other: "Other Expenses",
    employeeInfo: "Employee Information",
    addEmployee: "Add Employee",
    employeeName: "Employee Name",
    position: "Position",
    salary: "Salary (UZS)",
    employeeTin: "Employee TIN",
    removeEmployee: "Remove",
    generateFile: "Generate XLSX File",
    downloadFile: "Download XLSX File",
    formIncomplete: "Please fill out all required fields",

    // Example Recommendations
    deductionRecommendation: "Increase Eligible Deductions",
    deductionDescription:
      "We identified several additional business expenses that qualify for deductions under Uzbekistani tax code",
    vatRecommendation: "VAT Optimization Strategy",
    vatDescription:
      "Restructure your invoicing process to optimize VAT payments while maintaining full compliance",
    employeeRecommendation: "Employee Compensation Structure",
    employeeDescription:
      "Reorganize your employee compensation packages to reduce tax burden while benefiting employees",

    // Terms page
    termsTitle: "Terms and Conditions",
    termsSubtitle:
      "Please read these terms carefully before using our services",
    termsLastUpdated: "Last updated: 21 May 2025",
    termsIntro:
      'These Terms and Conditions ("Terms") govern your access to and use of the SaaS platform and related services (collectively, the "Service") operated by Smartsoliq LLC ("Company," "we," "our," or "us"). By registering an account, accessing, or using the Service, you ("Customer," "you," or "your") agree to be bound by these Terms. If you do not agree, you may not use the Service.',

    // Section 1: Definitions
    termsSection1Title: "1. Definitions",
    termsSectionTerm: "Term",
    termsSectionMeaning: "Meaning",
    termsDefAccount: '"Account"',
    termsDefAccountMeaning:
      "The workspace created by or for Customer to access the Service.",
    termsDefUser: '"Authorized User"',
    termsDefUserMeaning:
      "Any employee, contractor, or agent you permit to access the Service under your Account.",
    termsDefContent: '"Content"',
    termsDefContentMeaning:
      "Text, data, files, or other materials entered into or generated by the Service.",
    termsDefOutput: '"Output"',
    termsDefOutputMeaning:
      "Suggestions, analyses, or draft documents generated by the Service's AI models.",
    termsDefSubscription: '"Subscription"',
    termsDefSubscriptionMeaning:
      "The paid or free plan that specifies Service scope, limits, and fees.",

    // Section 2: Eligibility
    termsSection2Title: "2. Eligibility and Account Registration",
    termsSection2Para1:
      "The Service is intended solely for legal entities and business professionals. By opening an Account, you represent that you:",
    termsSection2Point1:
      "are duly organized and in good standing under the laws of your jurisdiction; and",
    termsSection2Point2: "have authority to bind the entity you represent.",
    termsSection2Para2:
      "You must keep Account credentials confidential. You are responsible for all activities under your Account, including those of Authorized Users.",

    // Section 3: Scope of Service
    termsSection3Title: "3. Scope of Service",
    termsSection3Functionality: "Functionality",
    termsSection3FunctionalityText: "The Service provides:",
    termsSection3Point1:
      "A conversational AI assistant trained on the Tax Code of the Republic of Uzbekistan, national accounting standards, and related regulations; and",
    termsSection3Point2:
      "Automated reconciliation utilities that compare data between Didox (ЭСКФ/ЭСФ) and 1C-compatible accounting reports.",
    termsSection3Beta: "Beta Features",
    termsSection3BetaText:
      'Certain features may be labeled "beta," "preview," or similar. They are provided as-is and may be changed or discontinued at any time.',
    termsSection3Integrations: "Third-Party Integrations",
    termsSection3IntegrationsText:
      "The Service may connect with software (e.g., 1C, Didox). Use of such integrations is subject to the relevant third-party terms, and we are not responsible for their acts or omissions.",

    // Section 4: Subscription
    termsSection4Title: "4. Subscription, Fees, and Payment",
    termsSection4Plans: "Plans and Pricing",
    termsSection4PlansText:
      "Fees, usage limits, and billing frequency are described on the Order Form or online checkout page.",
    termsSection4Invoicing: "Invoicing",
    termsSection4InvoicingText: "Unless otherwise agreed:",
    termsSection4InvoicePoint1:
      "Fees are invoiced annually in advance and payable within 10 calendar days.",
    termsSection4InvoicePoint2:
      "All payments are non-refundable except as expressly stated in § 10 (Warranties) or § 12 (Term & Termination).",
    termsSection4Taxes: "Taxes",
    termsSection4TaxesText:
      'Prices exclude value-added tax ("VAT"), withholding tax, or other governmental levies. You are responsible for all such taxes except those based on our net income.',

    // Section 5: Use Rights
    termsSection5Title: "5. Use Rights and Restrictions",
    termsSection5License: "License",
    termsSection5LicenseText:
      "Subject to these Terms, we grant you a non-exclusive, non-transferable, limited right for Authorized Users to access and use the Service during the Subscription Term.",
    termsSection5Prohibited: "Prohibited Uses",
    termsSection5ProhibitedText: "You shall not, nor allow any third party to:",
    termsSection5ProhibitedPoint1:
      "Reverse-engineer, decompile, or create derivative works of the Service;",
    termsSection5ProhibitedPoint2:
      "Use Output as official legal or tax advice without professional review;",
    termsSection5ProhibitedPoint3:
      "Upload unlawful, infringing, or personal-data-rich Content without a proper legal basis;",
    termsSection5ProhibitedPoint4:
      "Interfere with or disrupt the Service or attempt to gain unauthorized access.",
    termsSection5Obligations: "Customer Obligations",
    termsSection5ObligationsText: "You must:",
    termsSection5ObligationsPoint1:
      "Provide accurate data and keep your information current;",
    termsSection5ObligationsPoint2:
      "Verify any Output before relying on it for filings, contracts, or decision-making;",
    termsSection5ObligationsPoint3:
      "Comply with all applicable laws, including tax-secrecy and data-localization rules of Uzbekistan.",

    // Section 6: Intellectual Property
    termsSection6Title: "6. Intellectual Property",
    termsSection6Para1:
      "Service IP. We retain all rights, title, and interest in the Service, our AI models, and related documentation.",
    termsSection6Para2:
      "Customer IP. You retain all rights in Content you upload. You grant us a non-exclusive license to process and store Content to provide and improve the Service.",
    termsSection6Para3:
      "Output. Subject to your compliance with these Terms and applicable law, you own your Output. You acknowledge that Output may not be unique and that similar content may be generated for others.",

    // Section 7: Confidentiality
    termsSection7Title: "7. Confidentiality",
    termsSection7Para1:
      '"Confidential Information" means non-public information disclosed by either party that is designated confidential or would reasonably be understood as such.',
    termsSection7Para2:
      "Each party must protect the other's Confidential Information with at least the care it uses to protect its own, and use it solely for the purposes of these Terms.",
    termsSection7Para3:
      "Exclusions include information that is (a) publicly available, (b) already known, (c) independently developed, or (d) rightfully obtained from a third party.",

    // Section 8: Data Protection
    termsSection8Title: "8. Data Protection and Security",
    termsSection8Para1:
      "We implement industry-standard technical and organizational measures to safeguard Content.",
    termsSection8Para2:
      "We process personal data in accordance with our Privacy Policy, incorporated by reference.",
    termsSection8Para3:
      "If you import personal data subject to Uzbek or foreign data-protection law, you are the data controller and remain responsible for providing all required notices and lawful bases.",

    // Section 9: Disclaimers
    termsSection9Title: "9. Disclaimers",
    termsSection9Advice: "No Professional Advice",
    termsSection9AdviceText:
      "The Service is an informational tool. Output does not constitute legal, tax, or accounting advice. You should consult qualified professionals and verify results before acting.",
    termsSection9AsIs: '"As Is"',
    termsSection9AsIsText:
      'Except as set out in § 10, the Service is provided "as is" and "as available." We disclaim all warranties—express, implied, statutory, or otherwise—including merchantability, fitness for a particular purpose, and non-infringement.',
    termsSection9Accuracy: "Data Accuracy",
    termsSection9AccuracyText:
      "We use up-to-date public laws and regulations, but statutory changes or data-entry errors may cause inaccuracies. You bear sole responsibility for validating Output and reconciliations.",

    // Section 10: Limited Warranties
    termsSection10Title: "10. Limited Warranties",
    termsSection10Commitment: "Service Commitment",
    termsSection10CommitmentText:
      "We warrant that the Service will perform materially in accordance with documentation during the Subscription Term.",
    termsSection10Remedy: "Remedy",
    termsSection10RemedyText:
      "If we breach this warranty and cannot remedy within 30 days after written notice, you may terminate the affected Subscription and we will refund unused prepaid fees.",

    // Section 11: Limitation of Liability
    termsSection11Title: "11. Limitation of Liability",
    termsSection11Para1:
      "Indirect Damages. Except for liability arising from § 13 (Indemnification) or your payment obligations, neither party is liable for indirect, incidental, special, or consequential damages, including loss of profits or data, even if advised of the possibility.",
    termsSection11Para2:
      "Cap. Our aggregate liability under these Terms will not exceed the fees paid by you to us for the Service in the 12 months preceding the event giving rise to liability.",
    termsSection11Para3:
      "Exclusions. Nothing limits liability for gross negligence, wilful misconduct, or matters that cannot be limited under applicable law.",

    // Section 12: Term and Termination
    termsSection12Title: "12. Term and Termination",
    termsSection12Term: "Subscription Term",
    termsSection12TermText:
      "Begins on the Effective Date and continues for the period on the Order Form. It renews automatically for successive terms of equal length unless either party gives 30-day prior notice.",
    termsSection12Termination: "Termination for Cause",
    termsSection12TerminationText:
      "Either party may terminate if the other (a) materially breaches these Terms and fails to cure within 30 days, or (b) becomes insolvent or enters bankruptcy.",
    termsSection12Effect: "Effect of Termination",
    termsSection12EffectText: "Upon termination:",
    termsSection12EffectPoint1: "Your right to use the Service ceases;",
    termsSection12EffectPoint2:
      "We will, on request, make your Content available for export for 30 days and then delete it, except as legally required to retain;",
    termsSection12EffectPoint3: "Sections 6–9, 11–16 survive.",

    // Section 13: Indemnification
    termsSection13Title: "13. Indemnification",
    termsSection13Customer: "By Customer",
    termsSection13CustomerText:
      "You will defend and indemnify us against claims arising from (a) Content you submit, (b) your breach of these Terms, or (c) your violation of law.",
    termsSection13Company: "By Company",
    termsSection13CompanyText:
      "We will defend and indemnify you against third-party claims that the Service infringes their intellectual-property rights, provided you (a) promptly notify us, (b) allow us sole control of the defense, and (c) cooperate as reasonably requested.",
    termsSection13Exclusions: "Exclusions",
    termsSection13ExclusionsText:
      "We have no obligation for claims resulting from your combination of the Service with non-Company products, or use after notice of alleged infringement.",

    // Section 14: Modifications
    termsSection14Title: "14. Modifications to Terms or Service",
    termsSection14Text:
      "We may revise these Terms or modify the Service to reflect legal or business changes. We will provide at least 30 days' notice via email or in-app alert. Continued use after the effective date of changes constitutes acceptance.",

    // Section 15: Force Majeure
    termsSection15Title: "15. Force Majeure",
    termsSection15Text:
      "Neither party is liable for delay or failure caused by events beyond reasonable control, including natural disasters, war, cyber-attacks, labor disputes, government actions, or utility failures, provided the affected party uses reasonable efforts to resume performance.",

    // Section 16: Governing Law
    termsSection16Title: "16. Governing Law and Dispute Resolution",
    termsSection16Law: "Law",
    termsSection16LawText:
      "These Terms are governed by the laws of the Republic of Uzbekistan, without regard to conflict-of-laws principles.",
    termsSection16Resolution: "Informal Resolution",
    termsSection16ResolutionText:
      "The parties will attempt good-faith negotiation for 30 days before commencing formal proceedings.",
    termsSection16Arbitration: "Arbitration",
    termsSection16ArbitrationText:
      "Any dispute not resolved informally will be finally settled by arbitration under the Rules of the Tashkent International Arbitration Centre (TIAC). The language of arbitration is English. Judgment on the award may be entered in any court of competent jurisdiction.",

    // Contact
    termsContact:
      "If you have any questions about these Terms, please contact us at legal@soliqsmart.uz",
  },
  uz: {
    // Common
    appTitle: "SoliqSmart",
    loading: "Yuklanmoqda...",
    save: "Saqlash",
    cancel: "Bekor qilish",
    submit: "Yuborish",
    download: "Yuklab olish",
    upload: "Yuklash",
    success: "Muvaffaqiyatli!",
    error: "Xatolik",

    // Navigation
    home: "Asosiy",
    chat: "AI Yordamchi",
    terms: "Shartlar",
    uploadDocuments: "Hujjatlarni yuklash",
    optimization: "Soliq optimizatsiyasi",
    form: "Soliq shakli",

    // Language Selector
    language: "Til",
    english: "English",
    uzbek: "O'zbekcha",
    russian: "Русский",

    // Authentication
    login: "Kirish",
    signup: "Ro'yxatdan o'tish",
    email: "Elektron pochta",
    password: "Parol",
    confirmPassword: "Parolni tasdiqlang",
    phone: "Telefon raqami",
    authTitle: "Hisobga kirish",
    authSubtitle: "Davom etish uchun tizimga kiring yoki hisob yarating",
    noAccount: "Hisobingiz yo'qmi?",
    haveAccount: "Hisobingiz bormi?",
    loginFailed: "Kirish amalga oshmadi. Ma'lumotlaringizni tekshiring.",
    signupFailed: "Ro'yxatdan o'tish amalga oshmadi. Qaytadan urinib ko'ring.",
    passwordMismatch: "Parollar mos kelmaydi",

    // Hero Section
    heroTitle: "O'zbekiston bizneslar uchun aqlli soliq yechimlari",
    heroSubtitle:
      "AI-yordamida soliq strategiyangizni optimallashtirib, hujjatlarni soddalashtiring va biznesingiz salohiyatini oshiring",
    getStarted: "Boshlash",
    learnMore: "Batafsil ma'lumot",

    // Features
    featuresTitle: "Soliq boshqaruvini soddalashtiring",
    aiAssistantTitle: "AI Soliq yordamchisi",
    aiAssistantDesc:
      "Aqlli chat-bot orqali soliq savollariga tezkor javoblar oling",
    uploadTitle: "Hujjat yuklash",
    uploadDesc: "Moliyaviy hujjatlaringizni xavfsiz yuklang va tahlil qiling",
    optimizationTitle: "Soliq optimizatsiyasi",
    optimizationDesc:
      "Soliq majburiyatlaringizni kamaytirish uchun shaxsiy strategiyalar bilan tanishing",
    formTitle: "Soliq shakli generatori",
    formDesc: "my.soliq.uz uchun topshirishga tayyor shakllarni yarating",

    // Chat Assistant
    chatTitle: "AI Soliq yordamchisi",
    chatSubtitle:
      "O'zbekiston biznesingiz uchun har qanday soliq savollarini bering",
    chatPlaceholder: "QQS, daromad solig'i, chegirmalar haqida so'rang...",
    chatSend: "Yuborish",
    chatClear: "Chatni tozalash",
    loginPrompt:
      "Yordamchidan foydalanishni davom ettirish uchun tizimga kiring",

    // File Upload
    uploadTitle: "Hujjatlarni yuklash",
    uploadSubtitle: "Tahlil qilish uchun moliyaviy hujjatlaringizni yuklang",
    dragDropTitle: "Fayllarni shu yerga tashlang",
    dragDropSubtitle: "yoki ko'rib chiqish uchun bosing",
    uploadingStatus: "Yuklanmoqda...",
    uploadSuccess: "Yuklash muvaffaqiyatli!",
    uploadError: "Yuklash muvaffaqiyatsiz tugadi",
    supportedFormats: "Qo'llab-quvvatlanadigan formatlar: PDF, XLSX, CSV, JPG",
    analyzingDocument: "Hujjat tahlil qilinmoqda...",
    analysisComplete: "Tahlil yakunlandi!",

    // Tax Optimization
    optimizationTitle: "Soliq optimizatsiyasi",
    optimizationSubtitle:
      "Soliq yukingizni kamaytirish uchun maxsus tavsiyalar",
    savingsTitle: "Potentsial tejamkorlik",
    implementationTitle: "Amalga oshirish",
    complexityTitle: "Murakkablik",
    easy: "Oson",
    medium: "O'rtacha",
    complex: "Murakkab",

    // Tax Form
    formTitle: "Soliq shakli generatori",
    formSubtitle:
      "my.soliq.uz uchun XLSX faylini yaratish uchun shaklni to'ldiring",
    companyInfo: "Kompaniya ma'lumotlari",
    companyName: "Kompaniya nomi",
    tin: "Soliq to'lovchining identifikatsion raqami",
    businessType: "Biznes turi",
    financialInfo: "Moliyaviy ma'lumotlar",
    revenue: "Daromad (so'm)",
    expenses: "Xarajatlar (so'm)",
    officeCosts: "Ofis xarajatlari",
    marketing: "Marketing",
    salaries: "Ish haqi",
    other: "Boshqa xarajatlar",
    employeeInfo: "Xodimlar ma'lumotlari",
    addEmployee: "Xodim qo'shish",
    employeeName: "Xodim ismi",
    position: "Lavozim",
    salary: "Maosh (so'm)",
    employeeTin: "Xodim STIR",
    removeEmployee: "O'chirish",
    generateFile: "XLSX faylini yaratish",
    downloadFile: "XLSX faylini yuklab olish",
    formIncomplete: "Iltimos, barcha majburiy maydonlarni to'ldiring",

    // Example Recommendations
    deductionRecommendation: "Mavjud chegirmalarni ko'paytirish",
    deductionDescription:
      "O'zbekiston soliq kodeksiga muvofiq chegirmalar uchun arziydigan bir nechta qo'shimcha biznes xarajatlarini aniqladik",
    vatRecommendation: "QQS optimizatsiyasi strategiyasi",
    vatDescription:
      "To'liq muvofiqlikni saqlagan holda QQS to'lovlarini optimallashtirish uchun hisob-faktura jarayoningizni qayta tashkil qiling",
    employeeRecommendation: "Xodimlar kompensatsiya tuzilmasi",
    employeeDescription:
      "Xodimlarga foyda keltiradigan va soliq yukini kamaytiradigan xodimlar kompensatsiya paketlarini qayta tashkil qiling",

    // Terms page
    termsTitle: "Foydalanish shartlari va qoidalari",
    termsSubtitle:
      "Iltimos, xizmatlarimizdan foydalanishdan oldin ushbu shartlarni diqqat bilan o'qib chiqing",
    termsLastUpdated: "Oxirgi yangilanish: 21 may 2025",
    termsIntro:
      'Ushbu Foydalanish shartlari va qoidalari ("Shartlar") Smartsoliq MChJ ("Kompaniya", "biz", "bizning") tomonidan boshqariladigan SaaS platformasi va tegishli xizmatlarga (umumiy qilib, "Xizmat") kirishingiz va foydalanishingizni boshqaradi. Hisobingizni ro\'yxatdan o\'tkazish, Xizmatga kirish yoki undan foydalanish orqali siz ("Mijoz", "siz" yoki "sizning") ushbu Shartlarga rioya qilishga rozilik bildirasiz. Agar rozi bo\'lmasangiz, Xizmatdan foydalana olmaysiz.',

    // Section 1: Definitions
    termsSection1Title: "1. Ta'riflar",
    termsSectionTerm: "Atama",
    termsSectionMeaning: "Ma'nosi",
    termsDefAccount: '"Hisob"',
    termsDefAccountMeaning:
      "Xizmatga kirish uchun Mijoz tomonidan yoki Mijoz uchun yaratilgan ish maydoni.",
    termsDefUser: '"Vakolatli foydalanuvchi"',
    termsDefUserMeaning:
      "Hisobingiz ostida Xizmatga kirishga ruxsat bergan har qanday xodim, pudratchi yoki agent.",
    termsDefContent: '"Kontent"',
    termsDefContentMeaning:
      "Xizmatga kiritilgan yoki Xizmat tomonidan yaratilgan matn, ma'lumotlar, fayllar yoki boshqa materiallar.",
    termsDefOutput: '"Natija"',
    termsDefOutputMeaning:
      "Xizmatning AI modellari tomonidan yaratilgan tavsiyalar, tahlillar yoki hujjat loyihalari.",
    termsDefSubscription: '"Obuna"',
    termsDefSubscriptionMeaning:
      "Xizmat doirasi, cheklovlar va to'lovlarni belgilaydigan pullik yoki bepul reja.",

    // Section 2: Eligibility
    termsSection2Title: "2. Huquqiylik va hisobni ro'yxatdan o'tkazish",
    termsSection2Para1:
      "Xizmat faqat yuridik shaxslar va biznes mutaxassislari uchun mo'ljallangan. Hisobni ochish orqali, siz quyidagilarni tasdiqlaysiz:",
    termsSection2Point1:
      "yurisdiksiyangiz qonunlari bo'yicha tegishli tarzda tashkil etilgan va yaxshi holatdasiz; va",
    termsSection2Point2:
      "siz vakillik qilayotgan shaxsni bog'lash vakolatiga egasiz.",
    termsSection2Para2:
      "Hisob ma'lumotlarini maxfiy saqlashingiz kerak. Siz Hisobingiz ostidagi barcha faoliyatlar, shu jumladan Vakolatli foydalanuvchilar faoliyati uchun javobgarsiz.",

    // Section 3: Scope of Service
    termsSection3Title: "3. Xizmat doirasi",
    termsSection3Functionality: "Funksionallik",
    termsSection3FunctionalityText: "Xizmat quyidagilarni taqdim etadi:",
    termsSection3Point1:
      "O'zbekiston Respublikasi Soliq kodeksi, milliy buxgalteriya standartlari va tegishli qonun-qoidalar bo'yicha o'qitilgan suhbatdosh AI assistent; va",
    termsSection3Point2:
      "Didox (ESKF/ESF) va 1C-muvofiq buxgalteriya hisobotlari o'rtasidagi ma'lumotlarni solishtiradigan avtomatlashtirilgan moslashtirish vositalari.",
    termsSection3Beta: "Beta xususiyatlari",
    termsSection3BetaText:
      "Ba'zi xususiyatlar \"beta\", \"oldindan ko'rish\" yoki shunga o'xshash deb belgilanishi mumkin. Ular bor ko'rinishida taqdim etiladi va istalgan vaqtda o'zgartirilishi yoki to'xtatilishi mumkin.",
    termsSection3Integrations: "Uchinchi tomon integratsiyalari",
    termsSection3IntegrationsText:
      "Xizmat dasturiy ta'minot bilan bog'lanishi mumkin (masalan, 1C, Didox). Bunday integratsiyalardan foydalanish tegishli uchinchi tomon shartlariga bog'liq bo'lib, biz ularning harakatlari yoki harakatsizligi uchun javobgar emasmiz.",

    // Section 4: Subscription
    termsSection4Title: "4. Obuna, to'lovlar va to'lov",
    termsSection4Plans: "Rejalar va narxlar",
    termsSection4PlansText:
      "To'lovlar, foydalanish cheklovlari va hisob-kitob chastotasi Buyurtma shaklida yoki onlayn chek sahifasida tasvirlangan.",
    termsSection4Invoicing: "Hisob-faktura yuborish",
    termsSection4InvoicingText: "Boshqacha kelishilmagan bo'lsa:",
    termsSection4InvoicePoint1:
      "To'lovlar har yili oldindan hisob-faktura qilinadi va 10 kalendar kun ichida to'lanishi kerak.",
    termsSection4InvoicePoint2:
      "Barcha to'lovlar § 10 (Kafolatlar) yoki § 12 (Muddat va tugatish) da aniq ko'rsatilgan holatlar bundan mustasno, qaytarilmaydi.",
    termsSection4Taxes: "Soliqlar",
    termsSection4TaxesText:
      "Narxlarga qo'shilgan qiymat solig'i (\"QQS\"), ushlab qolinadigan soliq yoki boshqa davlat yig'imlari kirmaydi. Bizning sof daromadimizga asoslangan soliqlar bundan mustasno, siz bunday barcha soliqlar uchun javobgarsiz.",

    // Section 5: Use Rights
    termsSection5Title: "5. Foydalanish huquqlari va cheklovlar",
    termsSection5License: "Litsenziya",
    termsSection5LicenseText:
      "Ushbu Shartlarga rioya qilgan holda, biz sizga Obuna muddati davomida Vakolatli foydalanuvchilarga Xizmatga kirish va undan foydalanish uchun eksklyuziv bo'lmagan, o'tkazilmaydigan, cheklangan huquq beramiz.",
    termsSection5Prohibited: "Taqiqlangan foydalanish",
    termsSection5ProhibitedText:
      "Siz va uchinchi tomonlar quyidagilarni qilmasligingiz kerak:",
    termsSection5ProhibitedPoint1:
      "Xizmatni qayta tiklash, dekompilyatsiya qilish yoki hosila asarlar yaratish;",
    termsSection5ProhibitedPoint2:
      "Natijani professional ko'rib chiqishsiz rasmiy huquqiy yoki soliq maslahati sifatida ishlatish;",
    termsSection5ProhibitedPoint3:
      "Tegishli huquqiy asos bo'lmagan holda noqonuniy, intellektual mulk huquqini buzadigan yoki shaxsiy ma'lumotlarga boy kontent yuklash;",
    termsSection5ProhibitedPoint4:
      "Xizmatga aralashish yoki to'sqinlik qilish yoki ruxsatsiz kirishga urinish.",
    termsSection5Obligations: "Mijoz majburiyatlari",
    termsSection5ObligationsText: "Siz quyidagilarni qilishingiz kerak:",
    termsSection5ObligationsPoint1:
      "Aniq ma'lumotlar taqdim eting va ma'lumotlaringizni yangilab turing;",
    termsSection5ObligationsPoint2:
      "Hujjatlarga, shartnomalarga yoki qaror qabul qilishda ishlatishdan oldin har qanday Natijani tekshirish;",
    termsSection5ObligationsPoint3:
      "O'zbekistonning soliq-siri va ma'lumotlarni joylashtirish qoidalari kabi barcha qo'llaniladigan qonunlarga rioya qilish.",

    // Section 6: Intellectual Property
    termsSection6Title: "6. Intellektual mulk",
    termsSection6Para1:
      "Xizmat IP. Biz Xizmat, bizning AI modellar va tegishli hujjatlarga barcha huquqlarni, mulkiy huquqlarni va manfaatlarni saqlab qolamiz.",
    termsSection6Para2:
      "Mijoz IP. Siz yuklangan Kontentga barcha huquqlarni saqlab qolasiz. Siz bizga Xizmatni taqdim etish va takomillashtirish uchun Kontentni qayta ishlash va saqlash uchun eksklyuziv bo'lmagan litsenziya berasiz.",
    termsSection6Para3:
      "Natija. Ushbu Shartlar va qo'llaniladigan qonunlarga rioya qilish sharti bilan, siz o'z Natijangizga egalik qilasiz. Siz Natija noyob bo'lmasligi va o'xshash kontent boshqalar uchun yaratilishi mumkinligini tan olasiz.",

    // Section 7: Confidentiality
    termsSection7Title: "7. Maxfiylik",
    termsSection7Para1:
      "\"Maxfiy ma'lumot\" har qaysi tomon tomonidan oshkor qilingan, maxfiy deb belgilangan yoki oqilona ravishda shunday deb tushunilishi mumkin bo'lgan ommaviy bo'lmagan ma'lumotlarni anglatadi.",
    termsSection7Para2:
      "Har bir tomon boshqasining Maxfiy ma'lumotlarini kamida o'zining himoya qilish uchun foydalaniladigan e'tibor bilan himoya qilishi va faqat ushbu Shartlar maqsadlari uchun ishlatishi kerak.",
    termsSection7Para3:
      "Istisnolarga (a) ommaviy mavjud, (b) allaqachon ma'lum, (c) mustaqil ravishda ishlab chiqilgan yoki (d) uchinchi tomondan qonuniy tarzda olingan ma'lumotlar kiradi.",

    // Section 8: Data Protection
    termsSection8Title: "8. Ma'lumotlarni himoya qilish va xavfsizlik",
    termsSection8Para1:
      "Biz Kontentni himoya qilish uchun sanoat standartlaridagi texnik va tashkiliy choralarni amalga oshiramiz.",
    termsSection8Para2:
      "Biz shaxsiy ma'lumotlarni Maxfiylik siyosatimizga muvofiq qayta ishlaymiz, bu havola orqali kiritilgan.",
    termsSection8Para3:
      "Agar siz O'zbekiston yoki chet el ma'lumotlarni himoya qilish qonunlariga tegishli shaxsiy ma'lumotlarni import qilsangiz, siz ma'lumotlarni nazorat qiluvchi hisoblanasiz va barcha kerakli bildirishlar va qonuniy asoslarni taqdim etish uchun javobgar bo'lib qolasiz.",

    // Section 9: Disclaimers
    termsSection9Title: "9. Rad etishlar",
    termsSection9Advice: "Professional maslahat yo'q",
    termsSection9AdviceText:
      "Xizmat ma'lumot beruvishi vositadir. Natija huquqiy, soliq yoki buxgalteriya maslahatini tashkil etmaydi. Harakatga o'tishdan oldin malakali mutaxassislar bilan maslahatlashishingiz va natijalarni tasdiqlashingiz kerak.",
    termsSection9AsIs: '"Bor ko\'rinishida"',
    termsSection9AsIsText:
      "§ 10 da belgilangan holatlardan tashqari, Xizmat \"bor ko'rinishida\" va \"mavjud bo'lganda\" taqdim etiladi. Biz barcha kafolatlarni — aniq, nazarda tutilgan, qonuniy yoki boshqacha, shu jumladan savdoga yaroqlilik, ma'lum bir maqsadga muvofiqlik va huquqbuzarlikka yo'l qo'ymaslik kabi kafolatlarni rad etamiz.",
    termsSection9Accuracy: "Ma'lumotlar aniqligi",
    termsSection9AccuracyText:
      "Biz so'nggi ommaviy qonunlar va qoidalardan foydalanamiz, ammo qonuniy o'zgarishlar yoki ma'lumotlarni kiritishdagi xatolar noaniqliklar keltirib chiqarishi mumkin. Siz Natija va moslashtirish natijalarini tasdiqlash uchun yagona javobgarlikni o'z zimmangizga olasiz.",

    // Section 10: Limited Warranties
    termsSection10Title: "10. Cheklangan kafolatlar",
    termsSection10Commitment: "Xizmat majburiyati",
    termsSection10CommitmentText:
      "Biz Xizmat Obuna muddati davomida hujjatlarga muvofiq ravishda ishlashini kafolatlaymiz.",
    termsSection10Remedy: "Tuzatish chorasi",
    termsSection10RemedyText:
      "Agar biz ushbu kafolatni buzib, yozma xabarnomadan keyin 30 kun ichida tuzata olmasak, siz ta'sirga uchragan Obunani bekor qilishingiz mumkin va biz ishlatilmagan oldindan to'langan to'lovlarni qaytarib beramiz.",

    // Section 11: Limitation of Liability
    termsSection11Title: "11. Javobgarlikni cheklash",
    termsSection11Para1:
      "Bilvosita zararlar. § 13 (Tovon to'lash) yoki to'lov majburiyatlaringizdan kelib chiqadigan javobgarlik bundan mustasno, hech bir tomon bilvosita, tasodifiy, maxsus yoki oqibatli zararlar, shu jumladan foyda yoki ma'lumot yo'qotilishi uchun, hatto bunday imkoniyat haqida ogohlantirgan bo'lsa ham, javobgar emas.",
    termsSection11Para2:
      "Cheklash. Ushbu Shartlar doirasidagi umumiy javobgarligimiz javobgarlikka sabab bo'lgan hodisadan oldingi 12 oy ichida siz tomonidan bizga Xizmat uchun to'langan to'lovlardan oshmasligi kerak.",
    termsSection11Para3:
      "Istisnolar. Hech narsa qo'pol ehtiyotsizlik, ataylab xato qilish yoki qo'llaniladigan qonun bo'yicha cheklanishi mumkin bo'lmagan masalalar uchun javobgarlikni cheklamaydi.",

    // Section 12: Term and Termination
    termsSection12Title: "12. Muddat va bekor qilish",
    termsSection12Term: "Obuna muddati",
    termsSection12TermText:
      "Kuchga kirgan kundan boshlanadi va Buyurtma shaklida ko'rsatilgan davr davomida davom etadi. Agar biron-bir tomon 30 kunlik oldindan xabarnoma bermasa, u avtomatik ravishda teng uzunlikdagi keyingi muddatlar uchun yangilanadi.",
    termsSection12Termination: "Sabab uchun bekor qilish",
    termsSection12TerminationText:
      "Har qaysi tomon, agar boshqasi (a) ushbu Shartlarni jiddiy ravishda buzib, 30 kun ichida tuzata olmasa yoki (b) to'lovga qodir bo'lmay qolsa yoki bankrotlikka kirsa, bekor qilishi mumkin.",
    termsSection12Effect: "Bekor qilish natijasi",
    termsSection12EffectText: "Bekor qilishdan so'ng:",
    termsSection12EffectPoint1:
      "Xizmatdan foydalanish huquqingiz to'xtatiladi;",
    termsSection12EffectPoint2:
      "Biz, so'rov bo'yicha, Kontentingizni 30 kun davomida eksport qilish uchun taqdim etamiz va keyin qonunan saqlash kerak bo'lgan holatlar bundan mustasno, uni o'chirib tashlaymiz;",
    termsSection12EffectPoint3:
      "6-9, 11-16-bo'limlar amal qilishda davom etadi.",

    // Section 13: Indemnification
    termsSection13Title: "13. Tovon to'lash",
    termsSection13Customer: "Mijoz tomonidan",
    termsSection13CustomerText:
      "Siz (a) topshirgan Kontentingiz, (b) ushbu Shartlarni buzishingiz yoki (c) qonunni buzishingizdan kelib chiqadigan da'volardan bizni himoya qilasiz va tovon to'laysiz.",
    termsSection13Company: "Kompaniya tomonidan",
    termsSection13CompanyText:
      "Biz sizni Xizmat ularning intellektual-mulk huquqlarini buzadi degan uchinchi tomon da'volaridan, agar siz (a) bizni darhol xabardor qilsangiz, (b) bizga himoyani yakka boshqarishga ruxsat bersangiz va (c) oqilona tarzda so'ralganda hamkorlik qilsangiz, himoya qilamiz va tovon to'laymiz.",
    termsSection13Exclusions: "Istisnolar",
    termsSection13ExclusionsText:
      "Biz Xizmatni Kompaniyaga tegishli bo'lmagan mahsulotlar bilan birlashtirishingiz yoki taxmin qilingan huquqbuzarlik haqida xabarnoma berilgandan keyin foydalanishingiz natijasida kelib chiqadigan da'volar uchun majburiyatga ega emasmiz.",

    // Section 14: Modifications
    termsSection14Title: "14. Shartlar yoki Xizmatga o'zgartirishlar",
    termsSection14Text:
      "Biz huquqiy yoki biznes o'zgarishlarini aks ettirish uchun ushbu Shartlarni qayta ko'rib chiqishimiz yoki Xizmatni o'zgartirishimiz mumkin. Biz elektron pochta yoki ilovadagi ogohlantirish orqali kamida 30 kunlik xabarnoma beramiz. O'zgarishlar kuchga kirgandan keyin foydalanishni davom ettirish o'zgarishlarni qabul qilishni anglatadi.",

    // Section 15: Force Majeure
    termsSection15Title: "15. Force-majeur",
    termsSection15Text:
      "Hech bir tomon tabiiy ofatlar, urush, kiber-hujumlar, mehnat nizolari, hukumat harakatlari yoki kommunal xizmatlar uzilishlari kabi oqilona nazoratdan tashqari hodisalar tufayli yuzaga kelgan kechikish yoki bajarmaslik uchun javobgar emas, ta'sir qilgan tomon faoliyatni qayta boshlash uchun oqilona harakat qilishi sharti bilan.",

    // Section 16: Governing Law
    termsSection16Title: "16. Boshqaruvchi qonun va nizolarni hal qilish",
    termsSection16Law: "Qonun",
    termsSection16LawText:
      "Ushbu Shartlar O'zbekiston Respublikasi qonunlari bilan, qonuniy ziddiyat tamoyillariga e'tibor qaratmasdan, boshqariladi.",
    termsSection16Resolution: "Norasmiy hal qilish",
    termsSection16ResolutionText:
      "Tomonlar rasmiy jarayonlarni boshlashdan oldin 30 kun davomida yaxshi niyat bilan muzokaralar o'tkazishga harakat qilishadi.",
    termsSection16Arbitration: "Arbitraj",
    termsSection16ArbitrationText:
      "Norasmiy ravishda hal qilinmagan har qanday nizo Toshkent xalqaro arbitraj markazi (TIAC) qoidalari bo'yicha arbitraj orqali uzil-kesil hal qilinadi. Arbitraj tili ingliz tili hisoblanadi. Mukofot bo'yicha hukm vakolatli yurisdiksiya sudida chiqarilishi mumkin.",

    // Contact
    termsContact:
      "Agar ushbu Shartlar haqida savollaringiz bo'lsa, iltimos, legal@soliqsmart.uz orqali biz bilan bog'laning",
  },
  ru: {
    // Common
    appTitle: "SoliqSmart",
    loading: "Загрузка...",
    save: "Сохранить",
    cancel: "Отменить",
    submit: "Отправить",
    download: "Скачать",
    upload: "Загрузить",
    success: "Успешно!",
    error: "Ошибка",

    // Navigation
    home: "Главная",
    chat: "ИИ-ассистент",
    upload: "Загрузка документов",
    optimization: "Оптимизация налогов",
    form: "Налоговая форма",

    // Language Selector
    language: "Язык",
    english: "English",
    uzbek: "O'zbekcha",
    russian: "Русский",

    // Authentication
    login: "Вход",
    signup: "Регистрация",
    email: "Электронная почта",
    password: "Пароль",
    confirmPassword: "Подтвердите пароль",
    phone: "Номер телефона",
    authTitle: "Доступ к аккаунту",
    authSubtitle: "Войдите или создайте аккаунт для продолжения",
    noAccount: "Нет аккаунта?",
    haveAccount: "Уже есть аккаунт?",
    loginFailed: "Ошибка входа. Проверьте ваши данные.",
    signupFailed: "Ошибка регистрации. Пожалуйста, попробуйте снова.",
    passwordMismatch: "Пароли не совпадают",

    // Hero Section
    heroTitle: "Умные налоговые решения для бизнеса в Узбекистане",
    heroSubtitle:
      "Оптимизируйте налоговую стратегию, упростите подачу документов и максимизируйте потенциал вашего бизнеса с помощью ИИ",
    getStarted: "Начать",
    learnMore: "Узнать больше",

    // Features
    featuresTitle: "Упростите управление налогами",
    aiAssistantTitle: "ИИ-налоговый ассистент",
    aiAssistantDesc:
      "Получайте мгновенные ответы на налоговые вопросы от нашего интеллектуального чат-бота",
    uploadTitle: "Загрузка документов",
    uploadDesc: "Безопасно загружайте и анализируйте свои финансовые документы",
    optimizationTitle: "Оптимизация налогов",
    optimizationDesc:
      "Откройте для себя персонализированные стратегии минимизации налоговых обязательств",
    formTitle: "Генератор налоговых форм",
    formDesc: "Создавайте готовые к отправке формы для my.soliq.uz",

    // Chat Assistant
    chatTitle: "ИИ-налоговый ассистент",
    chatSubtitle:
      "Задавайте любые вопросы по налогам для вашего бизнеса в Узбекистане",
    chatPlaceholder: "Спросите о НДС, налоге на прибыль, вычетах...",
    chatSend: "Отправить",
    chatClear: "Очистить чат",
    loginPrompt:
      "Пожалуйста, войдите в систему, чтобы продолжить использование ассистента",

    // File Upload
    uploadTitle: "Загрузка документов",
    uploadSubtitle: "Загрузите свои финансовые документы для анализа",
    dragDropTitle: "Перетащите файлы сюда",
    dragDropSubtitle: "или нажмите для выбора",
    uploadingStatus: "Загрузка...",
    uploadSuccess: "Загрузка успешна!",
    uploadError: "Ошибка загрузки",
    supportedFormats: "Поддерживаемые форматы: PDF, XLSX, CSV, JPG",
    analyzingDocument: "Анализ документа...",
    analysisComplete: "Анализ завершен!",

    // Tax Optimization
    optimizationTitle: "Оптимизация налогов",
    optimizationSubtitle:
      "Индивидуальные рекомендации для снижения налоговой нагрузки",
    savingsTitle: "Потенциальная экономия",
    implementationTitle: "Реализация",
    complexityTitle: "Сложность",
    easy: "Легко",
    medium: "Средне",
    complex: "Сложно",

    // Tax Form
    formTitle: "Генератор налоговых форм",
    formSubtitle: "Заполните форму для создания файла XLSX для my.soliq.uz",
    companyInfo: "Информация о компании",
    companyName: "Название компании",
    tin: "Идентификационный номер налогоплательщика",
    businessType: "Тип бизнеса",
    financialInfo: "Финансовая информация",
    revenue: "Выручка (сум)",
    expenses: "Расходы (сум)",
    officeCosts: "Офисные расходы",
    marketing: "Маркетинг",
    salaries: "Зарплаты",
    other: "Другие расходы",
    employeeInfo: "Информация о сотрудниках",
    addEmployee: "Добавить сотрудника",
    employeeName: "Имя сотрудника",
    position: "Должность",
    salary: "Зарплата (сум)",
    employeeTin: "ИНН сотрудника",
    removeEmployee: "Удалить",
    generateFile: "Создать файл XLSX",
    downloadFile: "Скачать файл XLSX",
    formIncomplete: "Пожалуйста, заполните все обязательные поля",

    // Example Recommendations
    deductionRecommendation: "Увеличение допустимых вычетов",
    deductionDescription:
      "Мы определили несколько дополнительных бизнес-расходов, которые подходят для вычетов согласно налоговому кодексу Узбекистана",
    vatRecommendation: "Стратегия оптимизации НДС",
    vatDescription:
      "Реструктурируйте процесс выставления счетов для оптимизации платежей НДС при сохранении полного соответствия",
    employeeRecommendation: "Структура компенсации сотрудников",
    employeeDescription:
      "Реорганизуйте пакеты вознаграждения сотрудников для снижения налоговой нагрузки при одновременном обеспечении выгоды для сотрудников",
  },
};

export function getTranslation(lang: Language, key: string): string {
  const langObj = translations[lang];
  return langObj[key as keyof typeof langObj] || key;
}
