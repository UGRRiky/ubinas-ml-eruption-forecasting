%% FUNCIÓN PRINCIPAL DE CÁLCULO SH, CURTOSIS, ÍNDICE DE FRECUENCIA Y SSAM
function [entropia, curtosis, FreqIndex, ssam, timestamps] = calcular_parametros_completos_SSAM(senal, fs, file_start_time, ventana_segundos, solapamiento_porcentaje, filter_low, filter_high, filter_order)
    % Calcula Shannon Entropy, Curtosis, FreqIndex y SSAM [12-18 Hz]
    %
    % Parámetros adicionales respecto a la versión original:
    %   ssam - Vector con SSAM [12-18 Hz] por ventana
    
    % Parámetros para el cálculo (siguiendo tu metodología exacta)
    ventana = ventana_segundos * fs;  % ventana en muestras
    solapamiento = round(ventana * solapamiento_porcentaje / 100);  % solapamiento en muestras
    
    % Calcular el número de ventanas
    num_ventanas = floor((length(senal) - solapamiento) / (ventana - solapamiento));
    
    % Inicializar los vectores de parámetros
    entropia = zeros(1, num_ventanas);
    curtosis = zeros(1, num_ventanas);
    FreqIndex = zeros(1, num_ventanas);
    ssam = zeros(1, num_ventanas);  % NUEVO: SSAM
    
    % Diseñar filtros (como en tu ejemplo exacto)
    [b3, a3] = butter(filter_order, [filter_low/(fs/2) filter_high/(fs/2)], 'bandpass');  % [1 10]Hz
    [b4, a4] = butter(4, [1/(fs/2) 5.5/(fs/2)], 'bandpass');  % [1 5.5]Hz  
    [b5, a5] = butter(4, [6/(fs/2) 16/(fs/2)], 'bandpass');   % [6 16]Hz
    
    % NUEVO: Filtro para SSAM [5-10] Hz
    [b_ssam, a_ssam] = butter(4, [5/(fs/2) 10/(fs/2)], 'bandpass');
    
    % Calcular los parámetros para cada ventana (siguiendo tu código exacto)
    for i = 1:num_ventanas
        inicio = (i-1)*(ventana - solapamiento) + 1;
        fin = inicio + ventana - 1;
        segmento = senal(inicio:fin);
        
        % CRÍTICO: Verificar NaN en el segmento ORIGINAL
        if ~any(isnan(segmento))
            % Si el segmento NO tiene NaN, proceder con los cálculos
            
            % Filtrar segmento para Shannon/Curtosis/FreqIndex
            segmento_filtrado = filtfilt(b3, a3, segmento);
            segment4 = filtfilt(b4, a4, segmento_filtrado);
            segment5 = filtfilt(b5, a5, segmento_filtrado);
            
            % IMPORTANTE: Filtrar segmento ORIGINAL (sin NaN) para SSAM
            segment_ssam = filtfilt(b_ssam, a_ssam, segmento);
            
            % Calcular la entropía de Shannon
            pd = fitdist(segmento_filtrado, 'normal');
            Sor = sort(segmento_filtrado);
            y = pdf(pd, Sor);
            sh_temp = -sum(y .* log2(y));
            
            % VALIDACIÓN: Si Shannon < -1 → valor anómalo
            if sh_temp < -1
                % Valor anómalo detectado → TODOS los parámetros = NaN
                entropia(i) = NaN;
                curtosis(i) = NaN;
                FreqIndex(i) = NaN;
                ssam(i) = NaN;
            else
                % Shannon válido → calcular resto de parámetros
                entropia(i) = sh_temp;
                
                % Calcular la curtosis
                curtosis(i) = kurtosis(segmento_filtrado);
                
                % Calcular el índice de frecuencia
                Slow = segment4;
                Shigh = segment5;
                ENERlow = sum(Slow.*Slow)/(fin-inicio);
                ENERhigh = sum(Shigh.*Shigh)/(fin-inicio);
                FreqIndex(i) = log10(ENERhigh/ENERlow);
                
                % Calcular SSAM [12-18 Hz]
                % SSAM = mean(abs(señal_filtrada))
                ssam(i) = mean(abs(segment_ssam));
            end
            
        else
            % Si el segmento tiene NaN → TODOS los parámetros = NaN
            entropia(i) = NaN;
            curtosis(i) = NaN;
            FreqIndex(i) = NaN;
            ssam(i) = NaN;
        end
    end
    
    % Calcular timestamps (siguiendo tu metodología)
    desplazamiento = ventana - solapamiento;
    timestamps_seg = (0:(num_ventanas - 1)) * (desplazamiento / fs);
    
    % Convertir a formato datetime
    timestamps = file_start_time + seconds(timestamps_seg);
end