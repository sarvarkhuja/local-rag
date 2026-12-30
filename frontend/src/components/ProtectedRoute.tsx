
import React from 'react';
import { Navigate, useLocation } from 'react-router-dom';
import { useAuth } from '@/utils/authContext';
import { Card } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { useLanguage } from '@/utils/languageContext';

export const ProtectedRoute = ({ children }: { children: React.ReactNode }) => {
  const { user, loading } = useAuth();
  const location = useLocation();
  const { t } = useLanguage();

  if (loading) {
    return (
      <div className="w-full py-12 flex justify-center">
        <div className="animate-spin h-8 w-8 border-4 border-primary border-t-transparent rounded-full"></div>
      </div>
    );
  }

  if (!user) {
    return (
      <Card className="p-8 text-center">
        <h3 className="text-xl font-semibold mb-4">{t('loginPrompt')}</h3>
        <Button asChild>
          <Navigate to="/auth" state={{ from: location }} replace />
        </Button>
      </Card>
    );
  }

  return <>{children}</>;
};
