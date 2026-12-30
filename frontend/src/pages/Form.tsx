
import React from 'react';
import { Navbar } from '@/components/Navbar';
import { TaxForm } from '@/components/TaxForm';
import { useLanguage } from '@/utils/languageContext';

const Form = () => {
  const { t } = useLanguage();

  return (
    <div className="min-h-screen bg-background">
      <Navbar />
      <main className="page-container pt-32">
        <div className="mb-10 text-center">
          <h1 className="section-title">{t('formTitle')}</h1>
          <p className="section-subtitle">{t('formSubtitle')}</p>
        </div>
        <TaxForm />
      </main>
    </div>
  );
};

export default Form;
