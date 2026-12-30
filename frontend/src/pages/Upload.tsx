
import React from 'react';
import { Navbar } from '@/components/Navbar';
import { FileUpload } from '@/components/FileUpload';
import { useLanguage } from '@/utils/languageContext';
import { ProtectedRoute } from '@/components/ProtectedRoute';

const Upload = () => {
  const { t } = useLanguage();

  return (
    <div className="min-h-screen bg-background">
      <Navbar />
      <main className="page-container pt-32">
        <div className="mb-10 text-center">
          <h1 className="section-title">{t('uploadTitle')}</h1>
          <p className="section-subtitle">{t('uploadSubtitle')}</p>
        </div>
        <ProtectedRoute>
          <FileUpload />
        </ProtectedRoute>
      </main>
    </div>
  );
};

export default Upload;
