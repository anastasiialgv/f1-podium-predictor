1.	Opis Projektu
Aplikacja służy do przewidywania końcowej pozycji kierowców w wyścigach Formuły 1. Wykorzystuje ona algorytmy uczenia maszynowego do analizy korelacji między wynikami sesji treningowych, kwalifikacji oraz danymi historycznymi a ostatecznym wynikiem wyścigu.

2.	Źródło Danych (OpenF1)
Dane wykorzystane w projekcie pochodzą z OpenF1 — otwartego interfejsu API (open-source), który dostarcza w czasie rzeczywistym oraz historyczne dane z Formuły 1.
Zakres danych: Timing okrążeń, telemetria bolidów, komunikacja radiowa i wyniki sesji.
Dostępność: Dane historyczne są ogólnodostępne i nie wymagają autoryzacji, co pozwala na pełną transparentność i odtwarzalność wyników modelu.

3.	Przygotowanie i Czyszczenie Danych
Surowy zbiór danych został poddany procesowi czyszczenia, aby zwiększyć stabilność modelu i usunąć szum informacyjny.
Kluczowe zmiany w procesie przygotowywania danych:
•	Scalanie: dane są łączone w jeden plik csv 
•	Restrukturyzacja: każdy wiersz reprezentuje występ jednego kierowcy w wyścigu (łączymy w jeden wiersz wszystkie atrybuty składające się na jeden wyścig)
•	Usunięte kolumny: Zdecydowano o usunięciu kolumn Q2_seconds oraz Q3_seconds. Powodem była duża liczba brakujących wartości null w przypadku kierowców, którzy nie zakwalifikowali się do dalszych etapów kwalifikacji, co mogło wprowadzać model w błąd. Zamiast tego utworzone zostały flagi MadeQ2/ MadeQ3 informujące czy kierowca przeszedł dalej w kwalifikacjach.
•	Dodanie danych historycznych: dodane zostały kolumny takie jak „DriverAvgPosition_Last5” co pozwala na zwiększenie kontekstu jak poza tym jednym weekendem radzi sobie kierowca i zespół. Dla nowych kierowców/zespołów ustawiane są tutaj wartości domyślne.
•	Normalizacja: Dane zostały przygotowane tak, aby model operował na spójnych zakresach liczbowych.
•	Uzupełnianie danych: Brakujące czasy okrążeń (np. z powodu awarii w treningu) uzupełniono wartością "najwolniejszy czas + karna narzutka (np. 3 sekundy)", wychodząc z założenia, że w f1 brak czasu okrążenia jest złym wynikiem.

4.	Model i Metodyka
Model: Gradient Boosting Regressor
Metodyka: podział danych o wyścigach chronologiczny (wg daty wyściugu). Predykcje wykonywane sa na cały wyścig a nie jedno miejsce/kierowcę w wyścigu aby uniknąć wycieku danych. Podział danych 80 (zbiór treningowy)/20 (zbiór testowy). Targetem jest zmienna „Race Position” – pozycja każdego kierowcy w wyściugu.
Skuteczność (Miary jakościowe):
MAE: model średnio myli się o 2-3 pozycje względem faktycznego wyniku kierowcy
Trafność podium – metryka używana przez nas w czasie predykcji podium, model po zaprezentowaniu predykcji zwycięzców oraz faktycznych wyników ewaluuje poprawność w zakresie od 0/3 (żadne z pierwszych 3 miejsc nie zostało określone poprawnie) do 3/3 (wszystkie 3 miejsca określone poprawnie)
Trafność zwycięzcy – binarna metryka określająca poprawność predykcji P1
5.	Wektor Wejściowy (Features)
Model podejmuje decyzje na podstawie wektora cech, który obejmuje m.in.:
1. Pozycje Startowe i Kwalifikacyjne:
•	GridPosition: Oficjalna pozycja na polu startowym.
•	QualiPosition: Pozycja zajęta bezpośrednio w kwalifikacjach.
•	Quali_Relative: Różnica czasowa kierowcy względem najszybszego okrążenia w kwalifikacjach.
•	QualiToGridDiff: Różnica między wywalczoną pozycją a realnym miejscem startowym (uwzględnia kary techniczne).
•	Q1_seconds: Czas uzyskany w pierwszej części kwalifikacji (Q1).
•	MadeQ2: Zmienna binarna (0/1) – czy kierowca awansował do drugiej części kwalifikacji.
•	MadeQ3: Zmienna binarna (0/1) – czy kierowca awansował do finałowej części kwalifikacji.
2. Wyniki Sesji Treningowych (FP1, FP2, FP3):
•	FP1_BestLap, FP2_BestLap, FP3_BestLap: Najlepsze czasy okrążeń z poszczególnych treningów.
•	FP1_AvgLap, FP2_AvgLap, FP3_AvgLap: Średnie czasy okrążeń (wskaźnik tempa wyścigowego).
•	FP1_Laps, FP2_Laps, FP3_Laps: Liczba okrążeń przejechanych w każdej sesji (wskaźnik niezawodności i przygotowania).
•	DidFP1, DidFP2, DidFP3: Potwierdzenie udziału w danej sesji treningowej.
•	FP_BestLap: Najlepszy czas ze wszystkich trzech treningów łącznie.
•	FP_BestLap_Relative: Różnica między najlepszym czasem kierowcy w treningach a liderem sesji.
3. Statystyki Formy (Kierowca i Zespół):
•	DriverAvgPosition_Last5: Średnia pozycja końcowa kierowcy z ostatnich 5 wyścigów.
•	DriverAvgQuali_Last5: Średnia pozycja startowa kierowcy z ostatnich 5 weekendów.
•	TeamAvgPosition_Last5: Średnia pozycja obu bolidów zespołu z ostatnich 5 wyścigów (wskaźnik formy technicznej stajni).
•	DriverWins_Season: Skumulowana liczba zwycięstw kierowcy w bieżącym sezonie.
•	DriverPodiums_Season: Skumulowana liczba miejsc na podium w bieżącym sezonie.

6.	Instrukcja Instalacji i Uruchomienia
Dzięki technologii Docker (instrukcja instalacji znajduje się w punkcie 8), aplikacja jest w pełni przenośna i nie wymaga ręcznej instalacji środowiska Python ani bibliotek (takich jak pandas czy scikit-learn) na komputerze użytkownika. Wszystkie zależności są automatycznie konfigurowane wewnątrz kontenera.
Wymagania systemowe:
System operacyjny: Windows 10/11, macOS lub Linux.
Oprogramowanie: Zainstalowany i uruchomiony Docker Desktop.
Połączenie z internetem: Wymagane do pobrania plików oraz zbudowania obrazu.
Krok 1: Pobieranie plików z GitHub
•	Wejdź na stronę repozytorium: https://github.com/anastasiialgv/f1-podium-predictor.
•	Kliknij zielony przycisk [<> Code].
•	Wybierz opcję Download ZIP.
•	Po pobraniu, rozpakuj archiwum w wybranym miejscu na dysku.
Krok 2: Procedura uruchomienia (Docker)
•	Uruchom PowerShell, CMD lub Terminal wewnątrz folderu z rozpakowanym projektem.
•	Zbuduj obraz aplikacji: Wpisz poniższą komendę: docker build -t f1-predictor .
•	Uruchom kontener: Po zakończeniu budowania wpisz: docker run -p 8501:8501 f1-predictor
•	Otwórz przeglądarkę internetową i w pasku adresu wpisz: http://localhost:8501

7.	Tryb Predykcji Ręcznej (Manual Input)
Dla wyścigów, które jeszcze się nie odbyły, aplikacja oferuje moduł "New Race (Manual Input)". Pozwala on użytkownikowi na ręczne wprowadzenie aktualnej pozycji startowej (Grid) i statystyk kierowców, umożliwiając natychmiastowe uzyskanie prognozy bez konieczności aktualizacji baz danych CSV.

8.	Instrukcja pobierania i instalacji środowiska Docker
Krok 1: Pobieranie instalatora
•	Przejdź na oficjalną stronę producenta: https://www.docker.com/products/docker-desktop/..
•	Wybierz wersję odpowiednią dla Twojego systemu operacyjnego:
o	Download for Windows 
o	Download for Mac
o	Linux.
Krok 2: Instalacja 
•	Uruchom pobrany plik instalacyjny .exe.
•	Podczas instalacji upewnij się, że opcja "Use WSL 2 instead of Hyper-V" jest zaznaczona (zalecane dla lepszej wydajności).
•	Po zakończeniu instalacji system może poprosić o ponowne uruchomienie komputera (Restart).
Krok 3: Pierwsze uruchomienie i konfiguracja
•	Po restarcie uruchom aplikację Docker Desktop z menu Start.
•	Przy pierwszym uruchomieniu pojawi się okno z umową licencyjną (Service Agreement). Należy ją zaakceptować, aby przejść dalej.
•	Jeśli pojawi się komunikat o konieczności aktualizacji jądra Linux (WSL), kliknij w podany przez instalator link i postępuj zgodnie z instrukcjami Microsoftu (zazwyczaj wystarczy pobrać małą paczkę aktualizacyjną i ją zainstalować).
