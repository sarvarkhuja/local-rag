
import React from 'react';
import { Navbar } from '@/components/Navbar';
import { TaxOptimization } from '@/components/TaxOptimization';
import { useLanguage } from '@/utils/languageContext';

const Optimization = () => {
  const { t } = useLanguage();

  return (
    <div className="min-h-screen bg-background">
      <Navbar />
      <main className="page-container pt-32">
        <TaxOptimization />
      </main>
    </div>
  );
};

export default Optimization;
