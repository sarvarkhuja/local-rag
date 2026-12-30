
import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { Upload, FileText, CheckCircle, AlertCircle, Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { useToast } from '@/components/ui/use-toast';
import { useLanguage } from '@/utils/languageContext';
import { useAuth } from '@/utils/authContext';
import { supabase } from '@/integrations/supabase/client';
import { useNavigate } from 'react-router-dom';

export const FileUpload = () => {
  const { t } = useLanguage();
  const { toast } = useToast();
  const { user } = useAuth();
  const navigate = useNavigate();
  
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<'idle' | 'success' | 'error'>('idle');
  const [analysis, setAnalysis] = useState<string | null>(null);

  const onDrop = useCallback((acceptedFiles: File[]) => {
    if (acceptedFiles.length > 0) {
      setFile(acceptedFiles[0]);
      setUploadStatus('idle');
      setAnalysis(null);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'application/pdf': ['.pdf'],
      'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx'],
      'text/csv': ['.csv'],
      'image/jpeg': ['.jpg', '.jpeg'],
    },
    maxFiles: 1,
  });

  const handleUpload = async () => {
    if (!file || !user) {
      toast({
        title: t('error'),
        description: !user ? 'Please log in to upload files' : 'Please select a file to upload',
        variant: 'destructive',
      });
      return;
    }

    try {
      setUploading(true);
      setUploadStatus('idle');

      // Create a unique file path
      const fileExt = file.name.split('.').pop();
      const fileName = `${Math.random().toString(36).substring(2, 15)}.${fileExt}`;
      const filePath = `${user.id}/${fileName}`;

      // Upload to Supabase Storage
      const { error: uploadError } = await supabase.storage
        .from('tax_documents')
        .upload(filePath, file);

      if (uploadError) {
        throw uploadError;
      }

      // Get the file content for analysis
      setAnalyzing(true);
      const fileContent = await readFileContent(file);

      // Call Supabase Edge Function to analyze the document
      const { data: analysisData, error: analysisError } = await supabase.functions
        .invoke('analyze-tax-document', {
          body: { fileContent, fileType: fileExt },
        });

      if (analysisError) {
        throw analysisError;
      }

      // Save document record in the database with analysis
      const { error: dbError } = await supabase
        .from('documents')
        .insert({
          filename: file.name,
          file_path: filePath,
          user_id: user.id,
          analysis: analysisData.analysis,
        });

      if (dbError) {
        throw dbError;
      }

      setAnalysis(analysisData.analysis);
      setUploadStatus('success');
      toast({
        title: t('success'),
        description: t('uploadSuccess'),
      });
    } catch (error) {
      console.error('Upload error:', error);
      setUploadStatus('error');
      toast({
        title: t('error'),
        description: t('uploadError'),
        variant: 'destructive',
      });
    } finally {
      setUploading(false);
      setAnalyzing(false);
    }
  };

  // Helper function to read file content for different formats
  const readFileContent = async (file: File): Promise<string> => {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = (event) => {
        if (event.target?.result) {
          const content = event.target.result.toString();
          // For binary files like PDF, we'll only send the first part to avoid too large requests
          resolve(content.substring(0, 10000));
        } else {
          reject(new Error('Failed to read file content'));
        }
      };
      reader.onerror = (error) => reject(error);
      
      if (file.type === 'application/pdf' || file.type.includes('image/')) {
        reader.readAsBinaryString(file);
      } else {
        reader.readAsText(file);
      }
    });
  };

  return (
    <div className="w-full max-w-4xl mx-auto">
      {!user ? (
        <Card className="p-8 text-center">
          <h3 className="text-xl font-semibold mb-4">{t('loginPrompt')}</h3>
          <Button onClick={() => navigate('/auth')}>{t('login')}</Button>
        </Card>
      ) : (
        <>
          <div 
            {...getRootProps()} 
            className={`border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition-colors
              ${isDragActive ? 'border-primary bg-primary/5' : 'border-border hover:border-primary/50'}`}
          >
            <input {...getInputProps()} />
            <Upload className="w-12 h-12 mx-auto mb-4 text-primary" />
            <h3 className="text-xl font-semibold">{t('dragDropTitle')}</h3>
            <p className="text-muted-foreground mt-2">{t('dragDropSubtitle')}</p>
            <p className="text-sm text-muted-foreground mt-4">{t('supportedFormats')}</p>
          </div>

          {file && (
            <div className="mt-6">
              <div className="flex items-center gap-2 p-3 bg-muted rounded-md">
                <FileText className="text-primary" />
                <span className="flex-1 truncate">{file.name}</span>
                {uploadStatus === 'success' && <CheckCircle className="text-green-500" />}
                {uploadStatus === 'error' && <AlertCircle className="text-destructive" />}
              </div>
              
              <Button 
                onClick={handleUpload} 
                disabled={uploading || analyzing} 
                className="w-full mt-4"
              >
                {(uploading || analyzing) && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
                {uploading ? t('uploadingStatus') : 
                 analyzing ? t('analyzingDocument') : t('upload')}
              </Button>
            </div>
          )}

          {analysis && (
            <Card className="mt-8 p-6">
              <h3 className="text-xl font-semibold mb-4">{t('analysisComplete')}</h3>
              <div className="bg-muted p-4 rounded-md max-h-96 overflow-y-auto whitespace-pre-line">
                {analysis}
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
};
